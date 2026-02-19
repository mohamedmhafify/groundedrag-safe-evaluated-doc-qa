from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


state = {
    "summary": "",
    "recent": []
}

llm_summarize = ChatOllama(model="qwen2.5:7b-instruct-q4_K_M", temperature=0.0)

summarize_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a summarizer. Update the conversation summary.\n"
     "Rules:\n"
     "- Keep it short (max 6 bullet points).\n"
     "- Preserve important facts, decisions, numbers, names.\n"
     "- Use the same language as the user's messages.\n"),
    ("user",
     "Current summary:\n{summary}\n\n"
     "New messages:\n{new_messages}\n\n"
     "Return the UPDATED summary only.")
])

summarizer = summarize_prompt | llm_summarize | StrOutputParser()


def update_memory(state, user_msg, assistant_msg, keep_last=8):
    state["recent"].append(("user", user_msg))
    state["recent"].append(("assistant", assistant_msg))
    state["recent"] = state["recent"][-keep_last:]

    new_messages = "\n".join([f"{role}: {msg}" for role, msg in state["recent"]])

    state["summary"] = summarizer.invoke({
        "summary": state["summary"],
        "new_messages": new_messages
    }).strip()

    return state


def format_recent(state):
    if not state["recent"]:
        return "No recent conversation."

    return "\n".join([f"{role}: {msg}" for role, msg in state["recent"]])
