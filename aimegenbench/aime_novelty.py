"""Statement-only review of otherwise reward-positive problems against AIME."""

import json
from pathlib import Path

from . import prompts
from .novelty import canonical, cosine
from .provider import matches_schema

PROMPT = (
    "Compare the generated problem with each official AIME problem in the shortlist. "
    "Judge from the problem statements alone. For each pair, first identify the "
    "mathematical construction and central solving reduction in both problems. "
    "The generated problem passes only if it has significant mathematical variation. "
    "Mark duplicate if it reuses the exam problem's specific construction and "
    "central reduction, including equivalent encodings, relabelings, and changes "
    "to constants, wording, final requested quantity, or constraints that leave the "
    "core reduction intact. A common topic, stock contest framing, or standard "
    "technique alone is insufficient evidence of duplication. Name the shared "
    "structure and reduction when flagging a duplicate. To pass a close-looking pair, "
    "identify the mathematical difference and why the same central reduction is "
    "insufficient. Use null when you cannot tell. Return one decision per official "
    "problem using its supplied id. Give concise reasons in plain text."
)


def load_corpus(path):
    data = json.loads(Path(path).read_text())
    rows = data["official"] if isinstance(data, dict) else data
    if (
        not isinstance(rows, list)
        or not rows
        or any(
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"].strip()
            or not isinstance(row.get("problem"), str)
            or not row["problem"].strip()
            for row in rows
        )
    ):
        raise ValueError("AIME corpus must contain official problem IDs and statements")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("AIME corpus must have distinct problem IDs")
    return rows


def review_aime(problem, candidates, judge, label, *, model, effort):
    if not candidates:
        raise ValueError("AIME review requires a nonempty shortlist")
    exact = next(
        (row for row in candidates if canonical(row["problem"]) == canonical(problem)),
        None,
    )
    if exact:
        return {
            "decision": "duplicate",
            "matched_ids": [exact["id"]],
            "reason": "Exact statement",
            "candidates": candidates,
        }
    response = judge.complete(
        prompt=PROMPT,
        data={
            "problem": problem,
            "candidates": [
                {"id": row["id"], "problem": row["problem"]} for row in candidates
            ],
        },
        model=model,
        effort=effort,
        schema=prompts.NOVELTY_SCHEMA,
        label=label,
    )
    data = response.get("data")
    ids = {row["id"] for row in candidates}
    if not matches_schema(data, prompts.NOVELTY_SCHEMA):
        rows = []
    else:
        rows = data["decisions"]
    if len(rows) != len(ids) or {row["id"] for row in rows} != ids:
        decision, matched = "uncertain", []
    else:
        matched = [row["id"] for row in rows if row["duplicate"] is True]
        decision = (
            "duplicate"
            if matched
            else (
                "uncertain"
                if any(row["duplicate"] is None for row in rows)
                else "novel"
            )
        )
    return {
        "decision": decision,
        "matched_ids": matched,
        "candidates": candidates,
        "review": response,
    }


def apply_aime_reward(result, review):
    """Leave existing nonpositive results alone and preserve the pre-AIME reward."""
    if result.get("reward") != 1:
        return result
    result["pre_aime_reward"] = result["reward"]
    result["aime_novelty"] = review
    if review["decision"] == "duplicate":
        result.update(reward=0, status="aime_duplicate")
    elif review["decision"] != "novel":
        result.update(reward=None, status="aime_novelty_unresolved")
    return result


class AimeNovelty:
    def __init__(
        self,
        archive,
        embeddings,
        embedding_model,
        corpus,
        judge,
        *,
        model,
        effort=None,
        top_k,
    ):
        self.archive = archive
        self.embeddings = embeddings
        self.embedding_model = embedding_model
        self.corpus = tuple(corpus)
        self.judge = judge
        self.model = model
        self.effort = effort
        self.top_k = top_k
        if top_k < 1:
            raise ValueError("top_k must be positive")
        ids = [row["id"] for row in self.corpus]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("AIME corpus must have distinct problem IDs")

    def shortlist(self, problem):
        exact = [
            dict(row, cosine=1.0)
            for row in self.corpus
            if canonical(row["problem"]) == canonical(problem)
        ]
        if exact:
            return exact
        query = self.archive.vector(problem, self.embedding_model, self.embeddings)
        candidates = [
            dict(
                row,
                cosine=cosine(
                    query,
                    self.archive.vector(
                        row["problem"], self.embedding_model, self.embeddings
                    ),
                ),
            )
            for row in self.corpus
        ]
        return sorted(candidates, key=lambda row: -row["cosine"])[: self.top_k]

    def decide(self, problem, label):
        return review_aime(
            problem,
            self.shortlist(problem),
            self.judge,
            label,
            model=self.model,
            effort=self.effort,
        )
