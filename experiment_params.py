from langchain_ollama import OllamaLLM

prompt = "Give me a short analysis of the stock Apple (AAPL)."

# Different parameter settings to test
experiments = [
    {"temperature": 0.0, "top_p": 1.0, "top_k": 40},
    {"temperature": 0.7, "top_p": 0.9, "top_k": 40},
    {"temperature": 1.0, "top_p": 0.9, "top_k": 20},
    {"temperature": 1.2, "top_p": 0.8, "top_k": 10},
]

for i, params in enumerate(experiments, 1):
    print(f"\n=== Experiment {i} ===")
    print(f"Params: {params}")

    # ✅ Pass parameters at initialization
    llm = OllamaLLM(
        model="llama3.1:8b-instruct-q4_K_M",
        temperature=params["temperature"],
        top_p=params["top_p"],
        top_k=params["top_k"],
    )

    response = llm.invoke(prompt)
    print("Output:\n", response)
