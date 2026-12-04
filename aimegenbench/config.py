"""Benchmark settings. Model identifiers are supplied by the caller."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    formalizer_model: str
    reviewer_model: str
    solver_model: str
    novelty_model: str
    embedding_model: str
    answer_rungs: tuple[tuple[str, str, str | None, int], ...]
    token_rung: str
    token_threshold: float
    reward_design: str = "output-token-and-novelty-v1"
    formalizer_effort: str | None = None
    reviewer_effort: str | None = None
    novelty_effort: str | None = None
    judge_effort: str | None = None
    certifier_effort: str | None = None
    high_effort: str = "certification"
    early_exit: bool = False
    solver_concurrency: int = 1
    formalization_attempts: int = 2
    certifier_attempts: int = 3
    certifier_feedback: bool = True
    answer_attempts: int = 3
    novelty_top_k: int = 8
    novelty_cosine_threshold: float | None = None
    novelty_cosine_low_threshold: float | None = None
    reject_vacuous_zero: bool = True
    max_consecutive_certifier_failures: int | None = None
    calibration: str = "Caller-supplied settings"

    def __post_init__(self):
        self.answer_rungs = tuple(tuple(row) for row in self.answer_rungs)
        names = [row[0] for row in self.answer_rungs]
        if self.token_rung not in names or len(names) != len(set(names)):
            raise ValueError("Choose an existing token rung; rung IDs must be unique")
        if self.high_effort in names:
            raise ValueError(
                "Certification and answer attempts need different rung IDs"
            )
        for name, model, effort, cap in self.answer_rungs:
            if not name or not model or type(cap) is not int or cap < 1:
                raise ValueError(
                    "An answer rung needs an ID, model, effort and positive output cap"
                )
        if (
            isinstance(self.token_threshold, bool)
            or not isinstance(self.token_threshold, (int, float))
            or not math.isfinite(self.token_threshold)
            or self.token_threshold < 0
        ):
            raise ValueError("Provide a finite nonnegative token threshold")
        for value in (
            self.solver_concurrency,
            self.formalization_attempts,
            self.certifier_attempts,
            self.answer_attempts,
            self.novelty_top_k,
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "Concurrency, attempt counts and retrieval depth must be positive integers"
                )

    def effective_token_threshold(self):
        return self.token_threshold

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def fingerprint(self):
        from . import prompts
        from .answer_rungs import ANSWER_PROMPT

        payload = {
            "settings": asdict(self),
            "prompt_version": prompts.PROMPT_VERSION,
            "answer_prompt": ANSWER_PROMPT,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
