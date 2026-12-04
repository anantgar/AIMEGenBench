"""Run the benchmark with caller-supplied clients and configuration."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .aime_novelty import AimeNovelty, load_corpus
from .config import Config
from .evaluator import Evaluator
from .execution import write_json
from .generation import load_generator
from .novelty import Archive
from .parallel import ParallelRun
from .prompts import GENERATOR
from .shutdown import controlled_run


def read_problems(path):
    text = path.read_text()
    rows = (
        json.loads(text)
        if path.suffix == ".json"
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list or JSON Lines file")
    problems = []
    for index, row in enumerate(rows):
        problem = row if isinstance(row, str) else row["problem"]
        if not isinstance(problem, str):
            raise ValueError("Problem statements must be strings")
        key = index if isinstance(row, str) else row.get("id", index)
        problems.append({"id": str(key), "problem": problem})
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aimegenbench", description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", required=True, help="Factory as module:function")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aime-corpus", type=Path)
    parser.add_argument("--aime-judge-model")
    parser.add_argument("--aime-judge-effort")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--problems", type=Path, help="JSON list or JSON Lines")
    source.add_argument(
        "--generate", type=int, help="Produce this many problems with the adapter"
    )
    args = parser.parse_args(argv)
    if bool(args.aime_corpus) != bool(args.aime_judge_model):
        parser.error("Supply both an AIME corpus and an AIME judge model")
    if args.workers < 1 or (args.generate is not None and args.generate < 1):
        parser.error("Counts must be positive")
    config = Config.load(args.config)
    inputs = read_problems(args.problems) if args.problems else []
    planned = args.generate or len(inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "run.json"
    if manifest.exists() != args.resume:
        parser.error("Use a new output directory or pass --resume for an existing run")
    clients = load_generator(args.adapter)(config=config, output=args.output)
    settings = {
        "config_hash": config.fingerprint(),
        "adapter": args.adapter,
        "input": (
            sha256(args.problems.read_bytes()).hexdigest() if args.problems else None
        ),
        "generated_count": args.generate,
        "planned": planned,
        "aime_corpus": (
            sha256(args.aime_corpus.read_bytes()).hexdigest()
            if args.aime_corpus
            else None
        ),
        "aime_model": args.aime_judge_model,
        "aime_effort": args.aime_judge_effort,
    }
    if args.resume and json.loads(manifest.read_text()) != settings:
        parser.error("The saved run uses different inputs or settings")
    if args.generate and "generator" not in clients:
        parser.error("The adapter must supply a generator for --generate")
    if not args.resume:
        write_json(manifest, settings)
    archive = Archive(args.output / "archive.sqlite")
    try:
        aime = None
        if args.aime_corpus:
            aime = AimeNovelty(
                archive,
                clients["embeddings"],
                config.embedding_model,
                load_corpus(args.aime_corpus),
                clients.get("aime_judge", clients["judges"]),
                model=args.aime_judge_model,
                effort=args.aime_judge_effort,
                top_k=config.novelty_top_k,
            )
        evaluator = Evaluator(
            config,
            clients["judges"],
            clients["embeddings"],
            clients["lean"],
            archive,
            "evaluation",
            solvers=clients["solvers"],
            formalizer=clients.get("formalizer"),
            reviewer=clients.get("reviewer"),
            novelty_judge=clients.get("novelty_judge"),
            certifier=clients.get("certifier"),
            aime_novelty=aime,
        )
        with controlled_run():
            runner = ParallelRun(
                evaluator,
                args.output,
                planned,
                inputs=inputs,
                prompt=GENERATOR,
                generator=clients.get("generator") if args.generate else None,
                evaluation_workers=args.workers,
            )
            runner.run()
        results = list(runner.results.values())
        scored = [r["reward"] for r in results if type(r.get("reward")) is int]
        write_json(
            args.output / "summary.json",
            {
                "planned": planned,
                "scored": len(scored),
                "net_reward": sum(scored),
                "stop_reason": runner.stop_reason,
            },
        )
        return 2 if runner.stop_reason else 0
    finally:
        archive.close()
