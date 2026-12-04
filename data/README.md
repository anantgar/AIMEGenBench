# Benchmark data

- [Golden v2](golden-v2.jsonl) contains 126 human-labeled problems, with 58
  positives and 68 negatives. It includes the 83-problem training split and
  43-problem validation split. Negative examples include routine, straightforward,
  repeated, incomplete, invalid, and non-unique problems. Labels are editorial.
- [Five AIME exams](aime-five-exams.jsonl) indexes all 75 problems in 2026 I and
  II, 2025 I and II, and 2024 II. This is the historical reference set used for
  the article's novelty check.

The manifests include original benchmark statements and link to official
contest statements hosted with permission at
[Po-Shen Loh's AIME archive](https://live.poshenloh.com/past-contests/aime).
The contest problems are copyright the Mathematical Association of America
(MAA AMC). The repository's MIT license does not cover contest problems.

To assemble runnable datasets locally with Python 3.11 or later and curl:

```sh
python data/materialize.py runs/datasets
```

Use `runs/datasets/golden-v2.jsonl` for calibration and
`--aime-corpus runs/datasets/aime-five-exams.json` for historical novelty.
The command downloads the referenced statements and preserves their source URLs.

The downloaded wording and diagrams follow the archive’s current transcriptions.
