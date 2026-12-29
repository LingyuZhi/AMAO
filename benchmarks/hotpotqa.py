# -*- coding: utf-8 -*-
# @Date    : 13/12/2026 20:15
# @Author  : lingyu
# @Desc    : HotpotQA data loading, distractor inputs and answer scoring.

import json
import re
import string
from collections import Counter
from pathlib import Path

from .benchmark import BaseBenchmark


_REMOVE_PUNCTUATION = str.maketrans("", "", string.punctuation)
_SPECIAL_ANSWERS = {"yes", "no", "noanswer"}


def _normalize_answer(answer: str) -> str:
    text = answer.lower().translate(_REMOVE_PUNCTUATION)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score_answer(prediction: str, reference: str) -> dict[str, float]:
    """Compute answer F1 and EM following HotpotQA's hotpot_evaluate_v1.py."""
    prediction = _normalize_answer(prediction)
    reference = _normalize_answer(reference)
    em = int(prediction == reference)
    if prediction in _SPECIAL_ANSWERS or reference in _SPECIAL_ANSWERS:
        return {"f1": float(em), "em": em}

    predicted_tokens = prediction.split()
    reference_tokens = reference.split()
    overlap = (Counter(predicted_tokens) & Counter(reference_tokens)).total()
    if not overlap:
        return {"f1": 0.0, "em": em}

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return {"f1": f1, "em": em}


class HotpotQABenchmark(BaseBenchmark):
    def _load_data(self, data_path: Path) -> dict[str, dict]:
        with data_path.open(encoding="utf-8") as file:
            return {sample["_id"]: sample for sample in json.load(file)}

    def article_titles(self, query_id: str) -> list[str]:
        return [title for title, _ in self._samples[query_id]["context"]]

    def build_problem(self, query_id: str) -> str:
        sample = self._samples[query_id]
        articles = [
            f"Title: {title}\n{''.join(sentences)}"
            for title, sentences in sample["context"]
        ]
        return f"Question: {sample['question']}\n\nContext:\n" + "\n\n".join(articles)

    def score(self, query_id: str, prediction: str) -> dict[str, float]:
        return score_answer(prediction, self._samples[query_id]["answer"])
