# llm.py

from langchain_core.language_models import BaseChatModel

# -----------------------------
# Google LLM Builder
# -----------------------------
def _google(model: str) -> BaseChatModel:
    """
    Create a Google VertexAI chat model.
    Supports: Gemini FlashLite, Flash, Pro, etc.
    """
    from langchain_google_vertexai import ChatVertexAI
    return ChatVertexAI(model_name=model)


# -----------------------------
# Provider registry
# Add new providers here.
# Example: REGISTRY["openai"] = _openai
# -----------------------------
REGISTRY = {
    "google": _google,
}


# -----------------------------
# Public Factory Function
# -----------------------------
def get_llm(model: str) -> BaseChatModel:
    """
    Factory to return an LLM instance.

    Expected format:
        "<provider>:<model_name>"

    Example:
        get_llm("google:gemini-2.5-flash-lite")
    """
    provider, name = model.split(":", 1)  # split into provider + model_name
    return REGISTRY[provider](name)       # call the correct builder