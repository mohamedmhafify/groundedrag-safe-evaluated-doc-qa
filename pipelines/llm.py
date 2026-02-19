from langchain_community.chat_models import ChatOllama


def build_llm(model_name="qwen2.5:7b-instruct-q4_K_M", temperature=0.3):
    return ChatOllama(model=model_name, temperature=temperature)
