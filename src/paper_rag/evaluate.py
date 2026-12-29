"""Measure retrieval quality and answer quality on a labelled question set.

A retrieved passage counts as relevant when it comes from the right paper and contains a
verbatim evidence phrase. Labels point at text, not at chunk ids, so they stay valid when
the chunking changes.
"""

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .answer import Answer, Answerer
from .pipeline import MODES, Mode, Pipeline
from .store import Passage

DEPTH = 10


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    document: str | None  # None: the corpus cannot answer this question
    evidence: list[str]
    keywords: list[list[str]]  # an answer needs one entry of every group


def load_questions(path: Path) -> list[Question]:
    return [Question(**json.loads(line)) for line in path.read_text("utf-8").splitlines() if line]


def _squash(text: str) -> str:
    """Drop case, spacing and punctuation, which PDF extraction changes at random."""
    return re.sub(r"[\W_]+", "", text.lower())


def is_relevant(question: Question, passage: Passage) -> bool:
    text = _squash(passage.text)
    return passage.document == question.document and any(
        _squash(phrase) in text for phrase in question.evidence
    )


def first_relevant_rank(question: Question, passages: list[Passage]) -> int | None:
    return next((i for i, p in enumerate(passages, 1) if is_relevant(question, p)), None)


def _interval(values: list[float], seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean."""
    rng = np.random.default_rng(seed)
    data = np.array(values)
    means = data[rng.integers(0, len(data), (10_000, len(data)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def evaluate_retrieval(pipeline: Pipeline, questions: list[Question], collection: str) -> dict:
    answerable = [q for q in questions if q.document]
    report = {}
    for mode in MODES:
        ranks, times = [], []
        for question in answerable:
            start = time.perf_counter()
            passages = pipeline.search(question.question, collection, DEPTH, mode)
            times.append((time.perf_counter() - start) * 1000)
            ranks.append(first_relevant_rank(question, passages))
        report[mode] = {
            "recall@1": statistics.mean(r == 1 for r in ranks),
            "recall@3": statistics.mean(r is not None and r <= 3 for r in ranks),
            "recall@10": statistics.mean(r is not None for r in ranks),
            "recall@10_ci": _interval([float(r is not None) for r in ranks]),
            "mrr@10": statistics.mean(1 / r if r else 0.0 for r in ranks),
            "median_ms": statistics.median(times),
            "missed@10": [q.id for q, r in zip(answerable, ranks, strict=True) if r is None],
        }
    return report


def grade(question: Question, answer: Answer, passages: list[Passage]) -> dict:
    text = answer.text.lower()
    if question.document is None:
        return {"abstained": not answer.found}
    return {
        "abstained": not answer.found,
        "correct": answer.found
        and all(any(k.lower() in text for k in group) for group in question.keywords),
        "cited_right_document": any(
            passages[c.passage].document == question.document for c in answer.citations
        ),
    }


def evaluate_answers(
    pipeline: Pipeline,
    answerer: Answerer,
    questions: list[Question],
    collection: str,
    top_k: int,
    mode: Mode = "hybrid",
) -> dict:
    """Calls the Claude API once per question."""
    rows = []
    for question in questions:
        passages = pipeline.search(question.question, collection, top_k, mode)
        answer = answerer.answer(question.question, passages)
        rows.append(
            {
                "id": question.id,
                "question": question.question,
                "answer": answer.text,
                "answerable": question.document is not None,
                **grade(question, answer, passages),
            }
        )
        print(f"  {question.id} done", flush=True)
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def share(group: list[dict], key: str) -> float | None:
        return statistics.mean(r[key] for r in group) if group else None

    return {
        "correct": share(answerable, "correct"),
        "cited_right_document": share(answerable, "cited_right_document"),
        "wrongly_abstained": share(answerable, "abstained"),
        "correctly_abstained": share(unanswerable, "abstained"),
        "rows": rows,
    }


def retrieval_table(report: dict) -> str:
    lines = [
        "| Search | Recall@1 | Recall@3 | Recall@10 (95% CI) | MRR@10 | Median time |",
        "|---|---|---|---|---|---|",
    ]
    for mode, r in report.items():
        low, high = r["recall@10_ci"]
        lines.append(
            f"| {mode} | {r['recall@1']:.0%} | {r['recall@3']:.0%} |"
            f" {r['recall@10']:.0%} ({low:.0%} to {high:.0%}) | {r['mrr@10']:.2f} |"
            f" {r['median_ms']:.0f} ms |"
        )
    return "\n".join(lines)
