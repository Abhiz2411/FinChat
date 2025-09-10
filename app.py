import os
import argparse
from typing import Dict, Any

from dotenv import load_dotenv
load_dotenv()

from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langgraph.graph import StateGraph, END
from langgraph.types import Command
from langchain_core.messages import SystemMessage, HumanMessage

from router import route
from edu_chain import answer_educational
from tools import get_stock_prices

import json
from typing import Any, Dict, List


############################
# Helpers
############################
def _extract_ticker(text: str) -> str:
    import re
    m = re.findall(r"\b[A-Z]{1,5}\b", text)
    return m[-1] if m else "AAPL"


def _coerce_prices_payload(raw: Any) -> Dict[str, List[Dict[str, Any]]]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return {}
    if not isinstance(raw, dict):
        return {}

    def _norm_list(lst, value_keys=("value", "close", "Close")):
        out = []
        for item in lst or []:
            d = item.get("date") or item.get("Date") or item.get("timestamp")
            v = None
            for k in value_keys:
                if k in item:
                    v = item[k]; break
            if v is None:
                for k, val in item.items():
                    if k.lower() != "date" and isinstance(val, (int, float)):
                        v = val; break
            if d is not None and v is not None:
                out.append({"date": d, "value": float(v)})
        return out

    norm = {}
    norm["prices"]       = _norm_list(raw.get("prices") or raw.get("price") or raw.get("closes"))
    norm["vwap"]         = _norm_list(raw.get("vwap"))
    norm["rsi"]          = _norm_list(raw.get("rsi"))
    norm["macd"]         = _norm_list(raw.get("macd"))
    norm["macd_signal"]  = _norm_list(raw.get("macd_signal") or raw.get("signal"))
    norm["stoch_k"]      = _norm_list(raw.get("stoch_k") or raw.get("%K"))
    norm["stoch_d"]      = _norm_list(raw.get("stoch_d") or raw.get("%D"))
    return norm


def format_indicators(prices: dict) -> str:
    """Turn tool_results JSON into a concise text summary for the LLM."""
    lines = []
    if "prices" in prices and prices["prices"]:
        last = prices["prices"][-1]
        lines.append(f"Latest Close: {last['value']:.2f} on {last['date']}")
    if "rsi" in prices and prices["rsi"]:
        lines.append(f"RSI: {prices['rsi'][-1]['value']:.2f}")
    if "macd" in prices and prices["macd"]:
        lines.append(f"MACD: {prices['macd'][-1]['value']:.2f}")
    if "macd_signal" in prices and prices["macd_signal"]:
        lines.append(f"Signal: {prices['macd_signal'][-1]['value']:.2f}")
    if "stoch_k" in prices and prices["stoch_k"]:
        lines.append(f"Stoch %K: {prices['stoch_k'][-1]['value']:.2f}")
    if "stoch_d" in prices and prices["stoch_d"]:
        lines.append(f"Stoch %D: {prices['stoch_d'][-1]['value']:.2f}")
    if "vwap" in prices and prices["vwap"]:
        lines.append(f"VWAP: {prices['vwap'][-1]['value']:.2f}")
    return "\n".join(lines)


############################
# Shared LLM
############################
ANALYST_SYSTEM = (
    "You are a professional equity analyst. "
    "Use the provided indicators to craft a structured, insightful stock analysis. "
    "Do NOT describe raw JSON. "
    "Always use this format:\n\n"
    "Overview\n"
    "Technicals\n"
    "Risks\n"
    "Catalysts\n"
    "Bottom Line\n"
)

# llm = OllamaLLM(model="llama3.1:8b-instruct-q4_K_M")
llm = OllamaLLM(
    model="llama3.1:8b-instruct-q4_K_M",
    temperature=0.7,
    top_p=0.9,
    top_k=40,
)


############################
# LangGraph State
############################
from typing import TypedDict, Optional

class GraphState(TypedDict):
    question: str
    mode: str
    tool_results: Dict[str, Any]
    final: Optional[str]


############################
# Nodes
############################
def route_node(state: GraphState) -> Command[GraphState]:
    mode = route(state["question"])
    return Command(update={"mode": mode})


def edu_node(state: GraphState) -> Command[GraphState]:
    q = state["question"]
    out = answer_educational(q)
    ans = out["answer"]
    cites = "\n".join(f"- [{s['id']}] {s['source']}" for s in out["sources"])
    final = f"{ans}\n\n**Sources**:\n{cites}"
    return Command(update={"final": final})


def analysis_tools_node(state: GraphState) -> Command[GraphState]:
    q = state["question"]
    ticker = _extract_ticker(q)
    try:
        if hasattr(get_stock_prices, "invoke"):
            if getattr(get_stock_prices, "args_schema", None):
                raw = get_stock_prices.invoke({"ticker": ticker})
            else:
                raw = get_stock_prices.invoke(ticker)
        else:
            raw = get_stock_prices(ticker)
    except Exception as e:
        raw = {"error": str(e)}

    payload = _coerce_prices_payload(raw)
    print("DEBUG prices keys:", list(payload.keys()))
    print("DEBUG price sample:", payload.get("prices", [])[:3])
    return Command(update={"tool_results": {"ticker": ticker, "prices": payload}})


def analysis_llm_node(state: GraphState) -> Command[GraphState]:
    tr = state["tool_results"]
    ticker = tr["ticker"]
    prices = tr["prices"]

    sys = SystemMessage(content=ANALYST_SYSTEM)
    indicators_text = format_indicators(prices)

    human = HumanMessage(content=(
        f"User asked: {state['question']}\n\n"
        f"Please analyze {ticker} stock using the technical indicators below. "
        f"Do not describe the raw numbers; instead interpret them like an equity analyst.\n\n"
        f"{indicators_text}"
    ))

    ai = llm.invoke([sys, human])
    if isinstance(ai, str):
        final_answer = ai.strip()
    else:
        final_answer = getattr(ai, "content", str(ai))

    return Command(update={"final": final_answer})


############################
# Graph Wiring
############################
def build_graph():
    g = StateGraph(GraphState)
    g.add_node("route", route_node)
    g.add_node("edu", edu_node)
    g.add_node("analysis_tools", analysis_tools_node)
    g.add_node("analysis_llm", analysis_llm_node)

    g.set_entry_point("route")

    def on_route(state: GraphState):
        if state["mode"] == "educational":
            return "edu"
        return "analysis_tools"

    g.add_conditional_edges("route", on_route, ["edu", "analysis_tools"])
    g.add_edge("analysis_tools", "analysis_llm")
    g.add_edge("edu", END)
    g.add_edge("analysis_llm", END)

    return g.compile()


def run_cli(question: str):
    app = build_graph()
    init = {"question": question, "mode": "", "tool_results": {}, "final": None}
    result = app.invoke(init)
    return result.get("final") or "(no answer produced)"


def run_for_ui(question: str):
    app = build_graph()
    init = {"question": question, "mode": "", "tool_results": {}, "final": None}
    state = app.invoke(init)
    return {
        "mode": state.get("mode"),
        "answer": state.get("final"),
        "tool_results": state.get("tool_results", {}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", "--question", dest="question", required=True,
                        help="Ask either an educational finance question or a stock analysis question.")
    args = parser.parse_args()
    print(run_cli(args.question))
