def build_llm(config: dict):
    provider = config.get("llm_provider", "ollama").lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=config.get("ollama_model", "llama3.2"),
            base_url=config.get("ollama_base_url", "http://localhost:11434"),
            temperature=0,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=config.get("anthropic_model", "claude-sonnet-4-6"),
            temperature=0,
        )

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Choose 'ollama' or 'anthropic'.")
