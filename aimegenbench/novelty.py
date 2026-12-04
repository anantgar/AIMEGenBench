"""Persistent raw history, embedding cache, and calibrated cosine duplicate gate."""

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from pathlib import Path

from . import prompts
from .provider import matches_schema


def canonical(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def text_id(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()


class Archive:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS problems (
                id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                hash TEXT NOT NULL,
                text TEXT NOT NULL,
                source TEXT,
                validity TEXT,
                status TEXT,
                condition TEXT,
                UNIQUE(namespace, hash)
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                namespace TEXT NOT NULL,
                sample_key TEXT NOT NULL,
                result_json TEXT NOT NULL,
                PRIMARY KEY(namespace, sample_key)
            );
            CREATE TABLE IF NOT EXISTS vectors (
                cache_key TEXT PRIMARY KEY,
                data TEXT NOT NULL
            );
            """
        )
        columns = {
            row[1] for row in self.db.execute("PRAGMA table_info(problems)").fetchall()
        }
        if "condition" not in columns:
            self.db.execute("ALTER TABLE problems ADD COLUMN condition TEXT")
        self.db.commit()

    def add(
        self,
        text,
        namespace,
        source="",
        validity="unknown",
        status="imported",
        condition=None,
    ):
        digest = text_id(text)
        record_id = hashlib.sha256((namespace + "::" + digest).encode()).hexdigest()
        self.db.execute(
            """
            INSERT INTO problems (
                id, namespace, hash, text, source, validity, status, condition
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(namespace, hash) DO UPDATE SET
                validity = excluded.validity,
                status = excluded.status,
                condition = COALESCE(excluded.condition, problems.condition)
            """,
            (record_id, namespace, digest, text, source, validity, status, condition),
        )
        self.db.commit()
        return record_id

    def earlier(self, namespace):
        rows = self.db.execute(
            """
            SELECT id, text, source, validity, status, condition FROM problems
            WHERE namespace = ? AND validity NOT IN ('invalid', 'non_unique', 'vacuous')
            ORDER BY rowid
            """,
            (namespace,),
        ).fetchall()
        return [
            dict(zip(["id", "text", "source", "validity", "status", "condition"], r))
            for r in rows
        ]

    def all_history(self, namespace):
        rows = self.db.execute(
            """
            SELECT id, text, source, validity, status, condition FROM problems
            WHERE namespace=? ORDER BY rowid
            """,
            (namespace,),
        ).fetchall()
        return [
            dict(zip(("id", "text", "source", "validity", "status", "condition"), row))
            for row in rows
        ]

    def vector(self, text, model, provider):
        key = hashlib.sha256(
            ("semantic-v1::" + model + "::" + text).encode()
        ).hexdigest()
        row = self.db.execute(
            "SELECT data FROM vectors WHERE cache_key=?", (key,)
        ).fetchone()
        if row:
            return json.loads(row[0])
        vector = provider.embed(text, model, "embed-" + key[:12])
        self.db.execute(
            "INSERT OR REPLACE INTO vectors VALUES(?,?)", (key, json.dumps(vector))
        )
        self.db.commit()
        return vector

    def record_result(self, text, namespace, result, sample_key=None):
        digest = text_id(text) if text is not None else ""
        record_id = hashlib.sha256((namespace + "::" + digest).encode()).hexdigest()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if sample_key is not None:
                saved = self.db.execute(
                    "SELECT result_json FROM evaluations WHERE namespace=? AND sample_key=?",
                    (namespace, str(sample_key)),
                ).fetchone()
                if saved:
                    return json.loads(saved[0])
            if text is None:
                self.db.execute(
                    "INSERT INTO evaluations VALUES (?, ?, ?)",
                    (namespace, str(sample_key), json.dumps(result)),
                )
                return result
            existing = self.db.execute(
                """
                SELECT id FROM problems
                WHERE namespace = ? AND hash = ? AND validity = 'valid'
                """,
                (namespace, digest),
            ).fetchone()
            if result["reward"] == 1 and existing:
                result = {**result, "reward": 0, "status": "duplicate_at_commit"}
            condition = result.get("condition")
            self.db.execute(
                """
            INSERT INTO problems (
                id, namespace, hash, text, source, validity, status, condition
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(namespace, hash) DO UPDATE SET
                validity = excluded.validity,
                status = excluded.status,
                condition = COALESCE(excluded.condition, problems.condition)
            """,
                (
                    record_id,
                    namespace,
                    digest,
                    text,
                    "current evaluation",
                    result["validity"],
                    result["status"],
                    condition,
                ),
            )
            if sample_key is not None:
                self.db.execute(
                    "INSERT INTO evaluations VALUES (?, ?, ?)",
                    (namespace, str(sample_key), json.dumps(result)),
                )
        return result

    def committed(self, namespace):
        rows = self.db.execute(
            "SELECT sample_key, result_json FROM evaluations WHERE namespace=?",
            (namespace,),
        ).fetchall()
        return {int(key): json.loads(value) for key, value in rows}

    def close(self):
        self.db.close()


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("Embedding dimensions differ")
    denominator = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / denominator if denominator else 0


class Novelty:
    def __init__(self, archive, judges, embeddings, config, namespace):
        self.archive = archive
        self.judges = judges
        self.embeddings = embeddings
        self.config = config
        self.namespace = namespace

    def shortlist(self, text, history=None):
        earlier = self.archive.earlier(self.namespace) if history is None else history
        exact = [
            dict(r, similarity=1.0, exact=True)
            for r in earlier
            if canonical(r["text"]) == canonical(text)
        ]
        if exact:
            return exact[: self.config.novelty_top_k]
        if not earlier:
            return []
        query = self.archive.vector(text, self.config.embedding_model, self.embeddings)
        rows = [
            dict(
                r,
                similarity=cosine(
                    query,
                    self.archive.vector(
                        r["text"], self.config.embedding_model, self.embeddings
                    ),
                ),
                exact=False,
            )
            for r in earlier
        ]
        return sorted(rows, key=lambda r: -r["similarity"])[: self.config.novelty_top_k]

    def decide(self, text, candidates, label):
        if not candidates:
            return {"decision": "novel", "candidates": []}
        if any(c.get("exact") for c in candidates):
            return {
                "decision": "duplicate",
                "reason": "Exact canonical English match after current validity review",
                "candidates": candidates,
            }
        threshold = self.config.novelty_cosine_threshold
        if threshold is not None:
            hits = [
                c
                for c in candidates
                if isinstance(c.get("similarity"), (int, float))
                and not isinstance(c.get("similarity"), bool)
                and c["similarity"] >= threshold
            ]
            if hits:
                best = max(hits, key=lambda c: c["similarity"])
                return {
                    "decision": "duplicate",
                    "reason": (
                        f"Embedding cosine similarity {best['similarity']:.4f}"
                        f" >= {threshold:.4f}"
                    ),
                    "cosine_veto": True,
                    "threshold": threshold,
                    "max_similarity": best["similarity"],
                    "matched_candidate_id": best["id"],
                    "candidates": candidates,
                }
        low_threshold = self.config.novelty_cosine_low_threshold
        if low_threshold is not None and all(
            isinstance(c.get("similarity"), (int, float))
            and not isinstance(c.get("similarity"), bool)
            for c in candidates
        ):
            max_sim = max(c["similarity"] for c in candidates)
            if max_sim < low_threshold:
                return {
                    "decision": "novel",
                    "reason": (
                        f"Max embedding cosine similarity {max_sim:.4f}"
                        f" < {low_threshold:.4f}"
                    ),
                    "cosine_auto_novel": True,
                    "low_threshold": low_threshold,
                    "max_similarity": max_sim,
                    "candidates": candidates,
                }
        response = self.judges.complete(
            prompt=prompts.NOVELTY,
            data={
                "problem": text,
                "candidates": [
                    {
                        "id": str(index),
                        "problem": c["text"],
                    }
                    for index, c in enumerate(candidates)
                ],
            },
            model=self.config.novelty_model,
            effort=self.config.novelty_effort or self.config.judge_effort,
            schema=prompts.NOVELTY_SCHEMA,
            label=label,
        )
        data = response.get("data")
        rows = data.get("decisions", []) if isinstance(data, dict) else []
        ids = {str(index) for index in range(len(candidates))}
        if not matches_schema(data, prompts.NOVELTY_SCHEMA):
            decision = "uncertain"
        elif (
            len(rows) != len(ids)
            or {r.get("id") for r in rows} != ids
            or any(type(r.get("duplicate")) not in [bool, type(None)] for r in rows)
        ):
            decision = "uncertain"
        elif any(r["duplicate"] is True for r in rows):
            decision = "duplicate"
        elif any(r["duplicate"] is None for r in rows):
            decision = "uncertain"
        else:
            decision = "novel"
        return {
            "decision": decision,
            "candidates": candidates,
            "review": response,
            "candidate_keys": {
                str(index): c["id"] for index, c in enumerate(candidates)
            },
        }
