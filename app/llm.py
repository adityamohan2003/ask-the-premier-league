"""
llm.py - choose the LLM provider from config. The rest of the app never
imports a provider directly, so switching provider is a one-line .env change.

Supported:
  groq          - free tier, very fast (Llama 3.3 70B by default)
  gemini        - Google Gemini, free tier
  azure_openai  - Azure OpenAI (what an enterprise like EY would typically use:
                  data stays in the company's Azure tenant, with Azure's
                  content filtering, private networking and access control)

All three are LangChain "chat models" with the same .invoke() method.
temperature=0 makes answers as repeatable as possible (good for SQL and evals).
"""

from app import config


def get_llm():
    provider = config.LLM_PROVIDER

    if provider == "groq":
        from langchain_groq import ChatGroq              # needs GROQ_API_KEY
        return ChatGroq(model=config.GROQ_MODEL, temperature=0)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI   # needs GOOGLE_API_KEY
        return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0)

    if provider == "azure_openai":
        # needs AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT
        from langchain_openai import AzureChatOpenAI
        return AzureChatOpenAI(
            azure_deployment=config.AZURE_OPENAI_DEPLOYMENT,
            api_version=config.AZURE_OPENAI_API_VERSION,
            temperature=0,
        )

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use groq, gemini or azure_openai.")


def ask_llm(llm, prompt: str) -> str:
    """Send one prompt, get plain text back.

    Some providers return the content as a list of parts instead of a string,
    so we join the text parts together to always get a string.
    """
    content = llm.invoke(prompt).content
    if isinstance(content, list):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part)
                          for part in content)
    return content.strip()
