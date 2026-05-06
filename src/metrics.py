from __future__ import annotations
import re
import string
from collections import Counter


def normalize_answer(text: str) -> str:
    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)
    def white_space_fix(s: str) -> str:
        return " ".join(s.split())
    def remove_punc(s: str) -> str:
        return "".join(ch for ch in s if ch not in set(string.punctuation))
    return white_space_fix(remove_articles(remove_punc(text.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens   = normalize_answer(ground_truth).split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall    = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: list[str]) -> float:
    return max(metric_fn(prediction, gt) for gt in ground_truths)


def compute_em(prediction: str, answers: list[str]) -> float:
    return metric_max_over_ground_truths(exact_match_score, prediction, answers)


def compute_f1(prediction: str, answers: list[str]) -> float:
    return metric_max_over_ground_truths(f1_score, prediction, answers)
