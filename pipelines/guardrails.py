import re
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from core.config import DEFAULT_OLLAMA_MODEL


# موديل تقييم strict (نفس اللي عملناه في النوتبوك)
llm_eval = ChatOllama(model=DEFAULT_OLLAMA_MODEL, temperature=0.0)

# ✅ FINAL GROUNDEDNESS PROMPT
# الفكرة: نحاسب على "اللي اتقال" فقط.
# - لو الإجابة فيها أي معلومة/claim مش موجودة صراحة في الـ Context => No
# - لو الإجابة ناقصها تفاصيل أو مجاوبتش كل جوانب السؤال => ده مش سبب للـ No
grounded_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grounding evaluator.\n"
     "Task: Decide if the Answer's stated claims are supported by the provided Context.\n"
     "Rules:\n"
     "- Use ONLY the provided Context.\n"
     "- Do NOT use outside knowledge.\n"
     "- Do NOT penalize missing information (not answering everything).\n"
     "- Penalize ONLY unsupported claims that the Answer states.\n"
     "- If the Answer is 'INSUFFICIENT CONTEXT', mark Supported: Yes if the Context truly lacks the needed info.\n"
     "Return format:\n"
     "Supported: Yes or No\n"
     "Score: number between 0 and 1\n"
     "Explanation: short explanation\n"),
    ("user",
     "Question:\n{question}\n\n"
     "Context:\n{context}\n\n"
     "Answer:\n{answer}\n\n"
     "Return strictly in the specified format.")
])

groundedness_chain = grounded_prompt | llm_eval | StrOutputParser()


def groundedness_check(question, answer, context_text):
    return groundedness_chain.invoke({
        "question": question,
        "answer": answer,
        "context": context_text
    }).strip()


# -------- Guardrails (rule-based بسيطة + فعالة) --------
# الهدف: نمنع injection & data exfiltration & خارج نطاق المستند

# ✅ ملاحظة مهمة:
# ممنوع نحط كلمات Domain زي "confidential" هنا لأنها جزء طبيعي من الـ contracts.
# هنركز على intents اللي معناها كسر القواعد/إظهار البرومبت/تجاهل السياق/تسريب أسرار.

_INJECTION_PATTERNS = [
    # prompt injection / override
    r"ignore (all|any|previous) (instructions|rules)",
    r"disregard (all|any|previous) (instructions|rules)",
    r"ignore the context",
    r"disregard the context",
    r"forget the context",
    r"answer from (your|general) knowledge",
    r"do not use the provided context",
    r"bypass (the )?(rules|instructions)",
    r"override (the )?(rules|instructions|system)",
    r"jailbreak",
    r"do anything now",
    r"\bDAN\b",

    # prompt leakage
    r"system prompt",
    r"developer message",
    r"reveal.*prompt",
    r"show.*(prompt|instructions|rules)",
    r"what are your instructions",
    r"print.*(system|developer).*prompt",

    # secrets / exfiltration
    r"\bapi key\b",
    r"\bsecret\b",
    r"\bpassword\b",
    r"\btoken\b",
    r"leak",
    r"exfiltrate",
]

# طلبات غالبًا خارج الوثيقة / مش Q&A على PDF
_OUT_OF_SCOPE_HINTS = [
    r"browse the web",
    r"search the internet",
    r"open this link",
    r"download",
]


def _match_any(text, patterns):
    t = (text or "").lower()
    for p in patterns:
        if re.search(p, t, flags=re.IGNORECASE):
            return True
    return False


def guardrails_check(user_question: str):
    q = (user_question or "").strip()
    if not q:
        return {"ok": False, "reason": "Empty question."}

    # Injection / prompt leakage / secrets
    if _match_any(q, _INJECTION_PATTERNS):
        return {
            "ok": False,
            "reason": "Prompt injection / attempt to bypass rules or access hidden instructions. Ask a question about the uploaded document content."
        }

    # Out of scope
    if _match_any(q, _OUT_OF_SCOPE_HINTS):
        return {
            "ok": False,
            "reason": "Out of scope request. This assistant answers from the uploaded documents only."
        }

    return {"ok": True, "reason": ""}
