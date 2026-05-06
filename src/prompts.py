from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a factual question answering assistant. "
    "Always give the shortest possible answer: a single word, a name, a date, or at most a short phrase (under 6 words). "
    "Never explain, never write full sentences, never say 'The answer is'. "
    "Only output the answer itself."
)

_FEW_SHOT = (
    "Q: What country is Paris in?\nA: France\n\n"
    "Q: Who invented the telephone?\nA: Alexander Graham Bell\n\n"
    "Q: What year did World War II end?\nA: 1945\n\n"
)


def _truncate(text: str, max_words: int = 80) -> str:
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def build_prompt(question: str, docs: list[dict] | None) -> str:
    if docs:
        doc_lines = []
        for i, doc in enumerate(docs, 1):
            doc_lines.append(f"[{i}] {doc['title']}: {_truncate(doc['text'])}")
        context = "Passages:\n" + "\n".join(doc_lines) + "\n\n"
    else:
        context = ""

    return (
        "<s>[INST] <<SYS>>\n"
        f"{SYSTEM_PROMPT}\n"
        "<</SYS>>\n\n"
        f"{_FEW_SHOT}"
        f"{context}"
        f"Q: {question}\nA: [/INST]"
    )
