"""Bounded generation/evaluation with coordinator-only, ordered archive commits."""

from collections import deque
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
import json

from .execution import write_json
from .generation import batch_prompt, parse_generated
from .novelty import text_id
from .provider import ProviderError
from .shutdown import check_stop, stop_run


def failed_result(index, status, problem=None, error=None):
    return {
        "id": str(index),
        "sample_index": index,
        "problem": problem,
        "reward": None,
        "status": status,
        "validity": "unknown",
        "error_type": error,
        "reference_attempts": [],
        "ladder": {},
        "stage_outcomes": dict.fromkeys(
            ("formalization", "review", "novelty", "reference"), "not_run"
        ),
    }


@contextmanager
def cancel_pending_on_exit(pending):
    """Cancel queued jobs before executor shutdown waits for in-flight jobs."""
    try:
        yield
    except BaseException:
        stop_run("PipelineInterrupted")
        raise
    finally:
        for future in pending:
            future.cancel()


class ParallelRun:
    """Only the caller thread touches SQLite, novelty state or final results.

    Workers own evaluator.last_result. Provider clients have thread-safe raw
    logs and a shared request limiter/cache. Lean jobs use unique sample labels.
    Early mode reserves history in generation order before scheduling solvers;
    full mode collects diagnostics first, then finalizes novelty in that order.
    """

    def __init__(
        self,
        evaluator,
        output,
        planned,
        *,
        generator=None,
        prompt=None,
        inputs=None,
        generation_workers=4,
        evaluation_workers=2,
        batch_size=1,
        call_store=None,
        generator_provider="custom",
        generator_model="generator",
        generator_reservation=8192,
    ):
        self.evaluator = evaluator
        self.output = Path(output)
        self.planned = planned
        self.generator = generator
        self.prompt = prompt
        self.inputs = inputs
        self.generation_workers = generation_workers
        self.evaluation_workers = evaluation_workers
        self.batch_size = batch_size
        self.call_store = call_store
        self.generator_provider = generator_provider
        self.generator_model = generator_model
        self.generator_reservation = generator_reservation
        self.checkpoints = self.output / "checkpoints"
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.results = evaluator.archive.committed(evaluator.namespace)
        if sorted(self.results) != list(range(len(self.results))):
            raise ValueError(
                "Archive commits must form a contiguous generation-order prefix"
            )
        self.history = {
            text_id(row["text"]): row
            for row in evaluator.archive.all_history(evaluator.namespace)
        }
        self.stop_reason = None
        self.certifier_health = {
            "completed": 0,
            "certified": 0,
            "consecutive_failures": 0,
            "stop_threshold": evaluator.config.max_consecutive_certifier_failures,
        }
        for index in sorted(self.results):
            self._update_certifier_health(self.results[index])

    def _update_certifier_health(self, result):
        """Count completed certification searches in generation order."""
        if not result.get("reference_attempts"):
            return
        health = self.certifier_health
        health["completed"] += 1
        if result.get("reference"):
            health["certified"] += 1
            health["consecutive_failures"] = 0
        else:
            health["consecutive_failures"] += 1

    def _certifier_health_tripped(self):
        threshold = self.certifier_health["stop_threshold"]
        return (
            threshold is not None
            and self.certifier_health["consecutive_failures"] >= threshold
        )

    def _path(self, index, stage):
        return self.checkpoints / f"{index:04}-{stage}.json"

    def _load(self, index, stage):
        path = self._path(index, stage)
        return json.loads(path.read_text()) if path.exists() else None

    def _generate(self, start, count):
        check_stop()
        arguments = {"prompt": batch_prompt(self.prompt, count), "index": start}
        try:
            execute = lambda retry: self.generator(**arguments)
            if self.call_store:
                output = self.call_store.call(
                    self.generator_provider,
                    self.generator_model,
                    "generate",
                    arguments,
                    self.generator_reservation,
                    execute,
                )
            else:
                output = execute(0)
            raw = {"arguments": arguments, "output": output, "requested_count": count}
            write_json(self.output / "generation-calls" / f"{start:04}.json", raw)
            items = parse_generated(output, count)
            error = None
        except ProviderError:
            raise
        except Exception as exception:
            items = []
            error = type(
                exception
            ).__name__  # Arbitrary hook errors can contain secrets.
            write_json(
                self.output / "generation-calls" / f"{start:04}.json",
                {"arguments": arguments, "requested_count": count, "error_type": error},
            )
            stop_run("GeneratorHookFailed")
            raise ProviderError(
                "Generator hook failed; raw request retained"
            ) from exception
        generated = []
        for offset in range(count):
            index = start + offset
            item = items[offset] if offset < len(items) else None
            row = {
                "id": str(index),
                "sample_index": index,
                "group_id": (
                    index // 5 if self.batch_size == 1 else start // self.batch_size
                ),
                "batch_position": index % 5 if self.batch_size == 1 else offset,
            }
            if item is None:
                row.update(
                    problem=None, generation_error=error or "missing_or_malformed_slot"
                )
            else:
                row.update(item)
            write_json(self._path(index, "generation"), row)
            generated.append(row)
        return generated

    def _work(self, item, stage, prepared=None):
        check_stop()
        index = item["sample_index"]
        saved = self._load(index, stage)
        if saved is not None:
            return saved
        worker = self.evaluator.fork()
        try:
            if stage in ("prepared", "evaluated"):
                result = self._load(index, "prepared")
                if result is None:
                    result = worker.prepare(
                        item["problem"], label=f"{index}-{item['id']}"
                    )
                    result.update(
                        id=item["id"],
                        sample_index=index,
                        generation_metadata=item.get("metadata", {}),
                        group_id=item.get("group_id", index // 5),
                    )
                    write_json(self._path(index, "prepared"), result)
            else:
                result = deepcopy(prepared)
            if stage in ("scored", "evaluated"):
                result = worker.score_candidate(result)
        except Exception:
            # Diagnostic snapshots are never treated as completed stage checkpoints.
            write_json(
                self._path(index, "interrupted"),
                worker.last_result
                or {"sample_index": index, "stage": stage, "status": "interrupted"},
            )
            raise
        write_json(self._path(index, stage), result)
        return result

    def _reserve_history(self, result):
        text = result.get("problem")
        if text is None:
            return
        # Valid statements enter novelty history regardless of reward.
        digest = text_id(text)
        condition = result.get("condition")
        if digest in self.history:
            self.history[digest].update(
                validity=result["validity"], status=result["status"]
            )
            if condition is not None:
                self.history[digest]["condition"] = condition
        else:
            import hashlib

            record_id = hashlib.sha256(
                (self.evaluator.namespace + "::" + digest).encode()
            ).hexdigest()
            self.history[digest] = {
                "id": record_id,
                "text": text,
                "source": "current evaluation",
                "validity": result["validity"],
                "status": result["status"],
                "condition": condition,
            }

    def _snapshot(self):
        ordered = [self.results[index] for index in sorted(self.results)]
        path = self.output / "results.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered)
        )
        temporary.replace(path)
        if self.generator:
            generated = [
                self._load(index, "generation") for index in range(self.planned)
            ]
            generated = [row for row in generated if row is not None]
            target = self.output / "generations.jsonl"
            temp = target.with_suffix(".jsonl.tmp")
            temp.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in generated)
            )
            temp.replace(target)

    def run(self):
        first = len(self.results)
        self._snapshot()  # Also repairs a crash between SQLite commit and JSONL export.
        if self._certifier_health_tripped():
            self.stop_reason = "certification_failure_threshold"
            return [self.results[index] for index in sorted(self.results)]
        prepared = {}
        completed = {}
        items = {}
        ready_prepare = deque()
        ready_score = deque()
        pending = {}
        active_evaluations = 0
        novelty_cursor = first
        commit_cursor = first

        with (
            ThreadPoolExecutor(max_workers=self.generation_workers) as generators,
            ThreadPoolExecutor(max_workers=self.evaluation_workers) as evaluators,
            cancel_pending_on_exit(pending),
        ):
            if self.generator:
                generation_futures = []
                for start in range(0, self.planned, self.batch_size):
                    count = min(self.batch_size, self.planned - start)
                    if start + count <= first:
                        continue
                    cached = [
                        self._load(index, "generation")
                        for index in range(start, start + count)
                    ]
                    if all(row is not None for row in cached):
                        for row in cached:
                            if row["sample_index"] >= first:
                                items[row["sample_index"]] = row
                                ready_prepare.append(row)
                    else:
                        future = generators.submit(self._generate, start, count)
                        pending[future] = ("generation", start)
                        generation_futures.append((future, start))

                for future, start in generation_futures:
                    try:
                        result = future.result()
                    except ProviderError as error:
                        self.stop_reason = type(error).__name__
                        stop_run(self.stop_reason)
                        break
                    finally:
                        pending.pop(future, None)
                    for item in result:
                        if item["sample_index"] >= first:
                            items[item["sample_index"]] = item
                            ready_prepare.append(item)
                self._snapshot()
            else:
                for index in range(first, self.planned):
                    row = {
                        **self.inputs[index],
                        "sample_index": index,
                        "group_id": index // 5,
                    }
                    items[index] = row
                    ready_prepare.append(row)

            while commit_cursor < self.planned:
                try:
                    check_stop()
                except ProviderError as error:
                    self.stop_reason = str(error)
                if self.stop_reason:
                    for future in pending:
                        future.cancel()
                    break
                while ready_prepare and ready_prepare[0].get("problem") is None:
                    item = ready_prepare.popleft()
                    result = failed_result(
                        item["sample_index"],
                        "generation_error",
                        error=item.get("generation_error"),
                    )
                    prepared[item["sample_index"]] = result
                    completed[item["sample_index"]] = result

                if self.evaluator.config.early_exit:
                    while novelty_cursor in prepared:
                        result = prepared.pop(novelty_cursor)
                        if self.evaluator._ready_for_scoring(result):
                            try:
                                admitted = self.evaluator.check_novelty(
                                    result,
                                    history=[
                                        row
                                        for row in self.history.values()
                                        if row["validity"]
                                        not in ("invalid", "non_unique", "vacuous")
                                    ],
                                )
                            except ProviderError as error:
                                self.stop_reason = type(error).__name__
                                stop_run(self.stop_reason)
                                break
                            except Exception:
                                self._snapshot()
                                raise
                            if admitted:
                                ready_score.append((items[novelty_cursor], result))
                            else:
                                completed[novelty_cursor] = result
                        else:
                            completed[novelty_cursor] = result
                        self._reserve_history(result)
                        novelty_cursor += 1

                # A commit can trigger the certification guard.
                while (
                    active_evaluations < self.evaluation_workers
                    and not self.stop_reason
                    and commit_cursor not in completed
                ):
                    if ready_score:
                        item, result = ready_score.popleft()
                        future = evaluators.submit(self._work, item, "scored", result)
                        pending[future] = ("scored", item["sample_index"])
                    elif ready_prepare:
                        item = ready_prepare.popleft()
                        if item.get("problem") is None:
                            result = failed_result(
                                item["sample_index"],
                                "generation_error",
                                error=item.get("generation_error"),
                            )
                            prepared[item["sample_index"]] = completed[
                                item["sample_index"]
                            ] = result
                            continue
                        stage = (
                            "prepared"
                            if self.evaluator.config.early_exit
                            else "evaluated"
                        )
                        future = evaluators.submit(self._work, item, stage)
                        pending[future] = (stage, item["sample_index"])
                    else:
                        break
                    active_evaluations += 1

                while commit_cursor in completed:
                    result = completed.pop(commit_cursor)
                    try:
                        result = self.evaluator.finalize_candidate(result)
                    except ProviderError as error:
                        self.stop_reason = type(error).__name__
                        stop_run(self.stop_reason)
                        break
                    except Exception:
                        self._snapshot()
                        raise
                    result = self.evaluator.archive.record_result(
                        result.get("problem"),
                        self.evaluator.namespace,
                        result,
                        sample_key=commit_cursor,
                    )
                    self.results[commit_cursor] = result
                    self._update_certifier_health(result)
                    write_json(
                        self.output / "certifier-health.json", self.certifier_health
                    )
                    write_json(self._path(commit_cursor, "final"), result)
                    self._snapshot()
                    print(
                        f"Sample {commit_cursor + 1}/{self.planned}: {result['status']} reward={result['reward']}",
                        flush=True,
                    )
                    commit_cursor += 1
                    if self._certifier_health_tripped():
                        self.stop_reason = "certification_failure_threshold"
                        write_json(
                            self.output / "health-alert.json",
                            {
                                "reason": self.stop_reason,
                                "completed": len(self.results),
                                "certifier_health": self.certifier_health,
                                "action": "Stopped; do not resume automatically.",
                            },
                        )
                        print(
                            "STOP: repeated certification failures; evaluation halted.",
                            flush=True,
                        )
                        stop_run(self.stop_reason)
                        break

                if self.stop_reason:
                    for future in pending:
                        future.cancel()
                    break
                if commit_cursor >= self.planned:
                    break
                if not pending:
                    if (
                        ready_prepare
                        or ready_score
                        or (
                            self.evaluator.config.early_exit
                            and novelty_cursor in prepared
                        )
                    ):
                        continue
                    raise RuntimeError("Pipeline stalled without a pending stage")
                finished, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in finished:
                    stage, index = pending.pop(future)
                    if stage != "generation":
                        active_evaluations -= 1
                    try:
                        result = future.result()
                    except ProviderError as error:
                        self.stop_reason = type(error).__name__
                        stop_run(self.stop_reason)
                        continue
                    if stage == "generation":
                        for item in result:
                            if item["sample_index"] >= first:
                                items[item["sample_index"]] = item
                                ready_prepare.append(item)
                    elif stage == "prepared":
                        prepared[index] = result
                    else:
                        completed[index] = result
        self._snapshot()
        return [self.results[index] for index in sorted(self.results)]
