import json
from pathlib import Path
import tempfile
import unittest

from aimegenbench import Config
from aimegenbench.cli import main
from aimegenbench.prompts import GENERATOR


class Fixture:
    def complete(self, *, label, data, **kwargs):
        if "-formal-" in label:
            value = {"condition": "value = (2+3 : ℝ)", "translation_notes": ""}
        elif label.endswith("-review"):
            value = {
                "validity": "non_unique" if "ambiguous" in data["problem"] else "valid",
                "faithful": "yes",
                "evidence": "fixture",
                "answer_given": False,
            }
        elif label.endswith("-aime"):
            value = {
                "decisions": [
                    {"id": c["id"], "duplicate": True, "reason": "fixture"}
                    for c in data["candidates"]
                ]
            }
        else:
            value = {"explanation": "fixture", "answer": 5, "proof": "by fixture"}
        return {"data": value}

    def solve(self, *, model, **kwargs):
        assert model in {"answer-worker", "other-worker"}
        return {
            "http_status": 200,
            "response_status": "completed",
            "text": "ANSWER: 5",
            "usage": {"output_tokens": 1000},
        }

    def embed(self, *args):
        return [1, 2]

    def compile(self, *args):
        return {"accepted": True, "status": "compiled"}

    def certify(self, *args):
        return {"accepted": True, "status": "compiled"}

    def generate(self, *, prompt, index):
        assert prompt == GENERATOR and index == 0
        return "Find the sum of two and three."


def build(*, config, output):
    fixture = Fixture()
    return {key: fixture for key in ("judges", "solvers", "embeddings", "lean")} | {
        "generator": fixture.generate
    }


class BenchmarkTests(unittest.TestCase):
    def test_cli_pipeline_with_arbitrary_models(self):
        config = Config(
            "formalizer",
            "reviewer",
            "certifier",
            "judge",
            "embeddings",
            (
                ("first", "other-worker", None, 4096),
                ("chosen", "answer-worker", None, 4096),
            ),
            "chosen",
            600,
        )
        from dataclasses import asdict

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = root / "settings.json"
            settings.write_text(json.dumps(asdict(config)))
            corpus = root / "aime.json"
            corpus.write_text(
                json.dumps([{"id": "a1", "problem": "An archive statement."}])
            )
            base = ["--config", str(settings), "--adapter", f"{__name__}:build"]
            for name, args, expected in (
                ("generated", ["--generate", "1"], 1),
                (
                    "aime",
                    [
                        "--generate",
                        "1",
                        "--aime-corpus",
                        str(corpus),
                        "--aime-judge-model",
                        "external-judge",
                    ],
                    0,
                ),
                ("ambiguous", ["--problems", str(root / "input.json")], -1),
            ):
                (root / "input.json").write_text('["Possibly ambiguous example."]')
                with self.subTest(name=name):
                    self.assertEqual(
                        main(base + args + ["--output", str(root / name)]), 0
                    )
                    report = json.loads((root / name / "summary.json").read_text())
                    self.assertEqual(report["net_reward"], expected)
                    self.assertEqual(
                        main(base + args + ["--output", str(root / name), "--resume"]),
                        0,
                    )


if __name__ == "__main__":
    unittest.main()
