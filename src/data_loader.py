from __future__ import annotations
import random
from dataclasses import dataclass


@dataclass
class QAExample:
    qid: str
    dataset: str
    question: str
    answers: list[str]
    docs: list[dict]  # each doc: {title: str, text: str}


def _parse_2wiki_context(context_str: str) -> list[dict]:
    docs = []
    parts = context_str.split("Title: ")
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if "\nPassage: " in part:
            title, passage = part.split("\nPassage: ", 1)
        elif "Passage: " in part:
            title, passage = part.split("Passage: ", 1)
        else:
            title, passage = part, ""
        docs.append({"title": title.strip(), "text": passage.strip()})
    return docs


def load_hotpotqa(split: str, n: int | None = None, seed: int = 42) -> list[QAExample]:
    from datasets import load_dataset
    raw = load_dataset("hotpot_qa", "distractor", split=split)
    examples = []
    for row in raw:
        docs = []
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            text = " ".join(sents)
            docs.append({"title": title, "text": text})
        examples.append(QAExample(
            qid=row["id"],
            dataset="hotpotqa",
            question=row["question"],
            answers=[row["answer"]],
            docs=docs,
        ))
    if n is not None:
        rng = random.Random(seed)
        random.Random(seed).shuffle(examples)
        examples = examples[:n]
    return examples


def load_2wikimultihop(n: int | None = None, seed: int = 42) -> list[QAExample]:
    from datasets import load_dataset
    raw = load_dataset("jerry128/RAG-RL-2Wiki-Eval-Final", split="train")
    examples = []
    for i, row in enumerate(raw):
        docs = _parse_2wiki_context(row["context"])
        answers = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
        examples.append(QAExample(
            qid=f"2wiki-{i}",
            dataset="2wikimultihop",
            question=row["question"],
            answers=answers,
            docs=docs,
        ))
    if n is not None:
        rng = random.Random(seed)
        rng.shuffle(examples)
        examples = examples[:n]
    return examples


def train_test_split(
    examples: list[QAExample],
    train_n: int,
    test_n: int,
    seed: int = 42,
) -> tuple[list[QAExample], list[QAExample]]:
    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)
    train = [examples[i] for i in order[:train_n]]
    test = [examples[i] for i in order[train_n: train_n + test_n]]
    return train, test
