# AIMEGenBench

A benchmark for generators of original, difficult AIME-style math problems. It
scores statements, checks a Lean certificate for the reference answer, probes
difficulty with answer-only attempts, and checks construction novelty within the
run. An optional AIME corpus adds a final historical novelty gate.

## Quick start

Install with Python 3.11 or later.

```sh
python -m pip install .
aimegenbench --help
```

Copy `examples/config.json` and supply model IDs, a token threshold, and one or
more answer rungs. Each rung specifies an ID, backend model, optional effort,
and output cap. The `token_rung` setting chooses which rung's output tokens
drive the threshold. Calibrate the threshold for your chosen model. Set
`answer_attempts` to control the number of calls per rung. Provider and ungraded responses are kept distinct
from verified wrong answers.

```sh
aimegenbench --config my-config.json --adapter my_adapter:build \
  --problems examples/problems.jsonl --output runs/first
```

For generated input, replace `--problems` with `--generate 30` and supply a
generator in the adapter. To add historical novelty, pass `--aime-corpus` and
`--aime-judge-model`. The corpus is a JSON list of objects with unique `id`
and `problem` fields. The judge reviews the nearest statements by cosine, up to `novelty_top_k`.
Start each run in a new output directory. Use `--resume` with the same settings
for interrupted work.

## Adapters

The factory receives `config` and `output` and returns these clients:

| Key | Interface |
| --- | --- |
| `judges` | `complete(prompt, data, model, effort, schema, label)` with keyword arguments. Returns a dict with parsed JSON under `data`. Use the supplied schema. |
| `solvers` | `solve(problem, model, effort, max_output_tokens, label)` with keyword arguments. Returns `http_status`, `response_status`, `text`, and `usage.output_tokens`. A complete answer ends with `ANSWER: <integer>` or `ANSWER: null`. |
| `embeddings` | `embed(text, model, label)` returns a fixed-length numeric vector. |
| `lean` | A checker exposing `compile(condition, label)` and `certify(condition, answer, proof, label)`. Return `accepted`, `status`, and diagnostic fields. Certification must check existence and uniqueness for the frozen statement. |
| `generator` | Optional callable with keyword arguments `prompt` and `index`. Returns the problem text or `{"problem": "...", "metadata": {...}}`. |

Optional `formalizer`, `reviewer`, `novelty_judge`, `certifier`, and
`aime_judge` clients override the default text judge for that stage. Send
requests through a model SDK, your own HTTP client, or a local harness. The
benchmark has no runtime dependency on a vendor SDK.

[The subprocess example](examples/harness_adapter.py) sends one JSON request
on stdin and reads one JSON response from stdout. Point
`AIMEGENBENCH_HARNESS` at your command and use
`PYTHONPATH=examples … --adapter harness_adapter:build`. That example uses the
bundled macOS-isolated Lean 4.19/mathlib checker and expects
`AIMEGENBENCH_MATHLIB` (prebuilt mathlib) and `AIMEGENBENCH_ELAN` (Elan
installation) in the environment. Other environments can supply an isolated
Lean checker through the same interface. Run untrusted model-generated proof
code only inside an appropriate security boundary.

## Rewards

- **+1** for certified problems that meet the difficulty and novelty requirements.
- **0** for an otherwise valid problem that misses a gate, or when no required certificate is available.
- **−1** for an established invalid statement, including a non-unique answer.
- **Unresolved** for indeterminate pipeline or judge responses.

## Exam diversity prompt

The article's final novelty pass uses the [exam diversity prompt with Lean](prompts/exam-diversity-with-lean.txt).
The [statement-only prompt](prompts/exam-diversity.txt) is available for comparison.

Give the judge a `statements` object keyed by statement ID and a `pairs` list
with an `id`, `earlier`, and `later` for each pair. The Lean variant also takes
a `lean_formalizations` object mapping the same IDs to the saved Lean
conditions. Use the original statements and their conditions as inputs.
The response contains one decision per pair with its `id`, `duplicate` verdict,
and `reason`. A duplicate verdict means the two problems should compete for
one slot in the same exam.

## Data and calibration

The [data directory](data/) contains the Golden v2 labels and splits and an
index of five recent AIME exams, with a command to assemble both datasets.
The MIT license applies to the benchmark code. See the data directory for
contest attribution.

Use `aimegenbench.reward_search.random_box_search` to search caller-supplied
weight ranges for a linear scoring rule that maximizes average precision.
Supply training labels and feature rows in a consistent column order, then
validate the resulting rule on held-out problems. Use output-side token
features for token-based calibration. The benchmark configuration takes a
caller-supplied token cutoff.
