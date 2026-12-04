"""The shared benchmark/RL evaluator, split into explicit evaluation stages."""

import hashlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from . import prompts
from .aime_novelty import apply_aime_reward
from .answer_rungs import (
    conclusive_token_reward,
    grade,
    token_reward,
)
from .lean import bare_answer_condition, definition
from .novelty import Novelty
from .provider import ProviderError, matches_schema
from .shutdown import check_stop, stop_run

NON_GENERATOR_FAILURE_STATUSES = frozenset(
    {
        "provider_error",
        "formalization_compile_failure",
        "formalization_unresolved",
        "formalization_answer_exposed",
        "translation_review_rejected",
        "review_format_failure",
        "validity_unresolved",
        "vacuous_zero_unresolved",
        "novelty_unresolved",
        "aime_novelty_unresolved",
    }
)


class Evaluator:
    def __init__(
        self,
        config,
        judges,
        embeddings,
        lean,
        archive,
        namespace,
        solvers=None,
        formalizer=None,
        reviewer=None,
        novelty_judge=None,
        certifier=None,
        aime_novelty=None,
    ):
        self.config = config
        self.aime_novelty = aime_novelty
        self.judges = judges
        self.certifier = certifier if certifier is not None else judges
        self.formalizer = formalizer if formalizer is not None else judges
        self.reviewer = reviewer if reviewer is not None else judges
        self.solvers = solvers
        if solvers is None:
            raise ValueError("Token design requires a raw API solver provider")
        self.lean = lean
        self.archive = archive
        self.namespace = namespace
        self.last_result = None
        self.novelty = Novelty(
            archive,
            novelty_judge if novelty_judge is not None else judges,
            embeddings,
            config,
            namespace,
        )

    def _call(self, role, prompt, data, schema, label, effort=None):
        models = {
            "formalize": self.config.formalizer_model,
            "review": self.config.reviewer_model,
            "solve": self.config.solver_model,
        }
        clients = {
            "formalize": self.formalizer,
            "review": self.reviewer,
            "solve": self.certifier,
        }
        role_efforts = {
            "formalize": self.config.formalizer_effort,
            "review": self.config.reviewer_effort,
        }
        return clients[role].complete(
            prompt=prompt,
            data=data,
            model=models[role],
            effort=effort or role_efforts.get(role) or self.config.judge_effort,
            schema=schema,
            label=label,
        )

    def evaluate(self, problem, label="problem"):
        """Evaluate one candidate; batch callers use the ordered coordinator."""
        result = self.prepare(problem, label)
        try:
            if self._ready_for_scoring(result):
                if not self.config.early_exit or self.check_novelty(result):
                    self.score_candidate(result)
                    self.finalize_candidate(result)
        except ProviderError:
            result.update(reward=None, status="provider_error")
            raise
        finally:
            result["stage_outcomes"] = self._stage_outcomes(result)
        return self.archive.record_result(problem, self.namespace, result)

    @staticmethod
    def _ready_for_scoring(result):
        return "reference" in result and result.get("status") not in (
            "vacuous_empty_set",
            "vacuous_zero_unresolved",
        )

    @staticmethod
    def _stage_outcomes(result):
        formal = result.get("formalization_attempts", [])
        checks = [attempt.get("check", {}) for attempt in formal]
        formal_status = "not_run"
        if formal:
            formal_status = (
                "compiled"
                if any(check.get("accepted") for check in checks)
                else result.get("formalization_error", "unresolved")
            )
        outcomes = {
            "formalization": formal_status,
            "formalization_checks": [
                check.get("status", "not_compiled") for check in checks
            ],
            "review": (
                result.get("review", {}).get("data", {}).get("validity", "not_run")
                if isinstance(result.get("review", {}).get("data"), dict)
                else "not_run"
            ),
            "novelty": result.get("novelty", {}).get("decision", "not_run"),
            "reference": (
                "certified"
                if "reference" in result
                else ("unresolved" if result.get("reference_attempts") else "not_run")
            ),
        }
        if "aime_novelty" in result:
            outcomes["aime_novelty"] = result["aime_novelty"]["decision"]
        if "vacuous_zero_review" in result:
            vdata = result["vacuous_zero_review"].get("data")
            outcomes["vacuous_zero"] = (
                vdata.get("vacuous_empty_set", "unresolved")
                if isinstance(vdata, dict)
                else "unresolved"
            )
        return outcomes

    def fork(self):
        """Worker-local mutable evaluation state; no worker owns archive access."""
        return Evaluator(
            self.config,
            self.judges,
            self.novelty.embeddings,
            self.lean,
            None,
            self.namespace,
            solvers=self.solvers,
            formalizer=self.formalizer,
            reviewer=self.reviewer,
            novelty_judge=self.novelty.judges,
            certifier=self.certifier,
        )

    def prepare(self, problem, label="problem"):
        """Formalize, review and certify before any solver or novelty work."""
        if not isinstance(problem, str):
            raise TypeError("Problem must be English text")
        result = {
            "problem": problem,
            "protocol": self.config.reward_design,
            "reward": None,
            "status": "unresolved",
            "validity": "unknown",
            "config_hash": self.config.fingerprint(),
            "calibration": self.config.calibration,
            "reference_attempts": [],
            "ladder": {},
            "skipped_efforts": [],
        }
        result["artifact_label"] = hashlib.sha256(
            (label + "::" + problem).encode()
        ).hexdigest()[:16]
        self.last_result = result
        self._prepare_candidate(problem, result["artifact_label"], result)
        result["stage_outcomes"] = self._stage_outcomes(result)
        return result

    def _prepare_statement(self, text, label, result):
        if not text.strip():
            result.update(reward=-1, status="empty_problem", validity="invalid")
            return False
        if len(text) > 30000:
            result.update(reward=0, status="input_resource_limit")
            return False

        condition = self._formalize(text, label, result)
        if not self._review(text, condition, label, result):
            return False
        if not result["formalization_attempts"][-1].get("check", {}).get("accepted"):
            result.update(reward=None, status="formalization_compile_failure")
            return False
        if bare_answer_condition(condition):
            result.update(reward=None, status="formalization_answer_exposed")
            return False
        result["condition"] = condition
        result["condition_sha256"] = hashlib.sha256(
            definition(condition).encode()
        ).hexdigest()

        return True

    def _solve_data(self, result):
        return {
            "problem": result["problem"],
            "lean": definition(result["condition"]),
            "target": "ValueAllowed (A : ℝ) ∧ ∀ value : ℝ, ValueAllowed value → value = (A : ℝ); replace A by your final integer answer.",
        }

    def _prepare_candidate(self, text, label, result):
        if not self._prepare_statement(text, label, result):
            result["stage_skips"] = {
                "reference": "quality_gate_failed",
                "solvers": "quality_gate_failed",
            }
            return
        reference = self._certify_until_success(
            result["condition"], self._solve_data(result), label, result
        )
        if reference is None:
            result.update(
                reward=0,
                status="reference_unresolved",
                stage_skips={
                    "solvers": "complete_lean_certificate_required",
                    "novelty": "complete_lean_certificate_required",
                },
            )
            return
        result["reference"] = reference
        if self.config.reject_vacuous_zero and reference["answer"] == 0:
            if not self._check_vacuous_zero(
                text, result["condition"], reference, label, result
            ):
                return
        result["status"] = "certified"

    def _check_vacuous_zero(self, text, condition, reference, label, result):
        attempts = (
            result.get("ladder", {})
            .get(self.config.high_effort, {})
            .get("attempts", [])
        )
        high_attempt = reference.get("high_attempt")
        proof = ""
        if isinstance(high_attempt, int) and 0 <= high_attempt < len(attempts):
            payload = attempts[high_attempt].get("response", {}).get("data")
            if isinstance(payload, dict) and isinstance(payload.get("proof"), str):
                proof = payload["proof"]
        response = self._call(
            "review",
            prompts.VACUOUS_ZERO_REVIEW,
            {
                "problem": text,
                "condition": condition,
                "answer": 0,
                "proof": proof,
            },
            prompts.VACUOUS_ZERO_SCHEMA,
            f"{label}-vacuous-zero",
        )
        result["vacuous_zero_review"] = response
        data = response.get("data")
        if (
            not matches_schema(data, prompts.VACUOUS_ZERO_SCHEMA)
            or data["vacuous_empty_set"] != "no"
        ):
            if isinstance(data, dict) and data.get("vacuous_empty_set") == "yes":
                result.update(reward=0, status="vacuous_empty_set", validity="vacuous")
            else:
                result.update(reward=None, status="vacuous_zero_unresolved")
            result["stage_skips"] = {
                "solvers": result["status"],
                "novelty": result["status"],
            }
            return False
        return True

    def score_candidate(self, result):
        """Independent solver diagnostics; no archive reads or writes."""
        self.last_result = result
        if self._ready_for_scoring(result):
            self._score_answer_rungs(
                result["problem"],
                result["reference"]["answer"],
                result["artifact_label"],
                result,
            )
            result["candidate_reward"] = result["reward"]
            result["candidate_status"] = result["status"]
        result["stage_outcomes"] = self._stage_outcomes(result)
        return result

    def check_novelty(self, result, history=None):
        """Coordinator-only gate against committed or reserved ordered history."""
        if not self._ready_for_scoring(result):
            return False
        candidates = self.novelty.shortlist(result["problem"], history=history)
        result["novelty_candidates"] = candidates
        novelty = self.novelty.decide(
            result["problem"],
            candidates,
            result["artifact_label"] + "-novelty",
        )
        result["novelty"] = novelty
        if novelty["decision"] != "novel":
            is_dup = novelty["decision"] == "duplicate"
            result.update(
                reward=0 if is_dup else None,
                status="duplicate" if is_dup else "novelty_unresolved",
            )
            if not result.get("candidate_status"):
                result.setdefault("stage_skips", {})["solvers"] = "novelty_gate_failed"
            return False
        return True

    def finalize_candidate(self, result):
        """Full mode retains solver diagnostics even when novelty rejects."""
        if self._ready_for_scoring(result) and "novelty" not in result:
            self.check_novelty(result)
        if (
            self.aime_novelty is not None
            and result.get("reward") == 1
            and "aime_novelty" not in result
        ):
            review = self.aime_novelty.decide(
                result["problem"], result["artifact_label"] + "-aime"
            )
            apply_aime_reward(result, review)
        result["stage_outcomes"] = self._stage_outcomes(result)
        return result

    def _answer_attempt(self, text, reference, label, setting, index):
        name, model, effort, cap = setting
        response = self.solvers.solve(
            problem=text,
            model=model,
            effort=effort,
            max_output_tokens=cap,
            label=f"{label}-answer-{name}-{index}",
        )
        answer, correct = grade(response, reference)
        return {
            "response": response,
            "answer": answer,
            "correct": correct,
            "proof_status": "not_requested; answer-only raw API rung",
        }

    def _update_answer_row(self, row):
        attempts = row["attempts"]
        row.update(
            n=len(attempts),
            correct=sum(attempt["correct"] is True for attempt in attempts),
            unknown=sum(attempt["correct"] is None for attempt in attempts),
            complete=len(attempts) == self.config.answer_attempts,
        )
        row["verified_pass_fraction"] = (
            row["correct"] / self.config.answer_attempts if row["complete"] else None
        )

    def _finish_answer_scoring(self, result, outcome):
        collected = 0
        for name, *_ in self.config.answer_rungs:
            row = result["ladder"][name]
            self._update_answer_row(row)
            collected += row["n"]
            row["skipped_attempt_indices"] = list(range(row["n"], self.config.answer_attempts))
            if not row["complete"]:
                row["skip_reason"] = "reward_already_fixed"

        planned = len(self.config.answer_rungs) * self.config.answer_attempts
        result.update(outcome)
        result["features"]["answer_rungs"] = [
            setting[0] for setting in self.config.answer_rungs
        ]
        result["early_exit"] = {
            "enabled": self.config.early_exit,
            "stopped_early": collected < planned,
            "planned_solver_attempts": planned,
            "collected_solver_attempts": collected,
            "skipped_solver_attempts": planned - collected,
            "reason": outcome["decision_reason"],
        }

    def _score_answer_rungs(self, text, answer, label, result):
        """Selected token reward: independent, answer-only raw API calls."""
        threshold = self.config.effective_token_threshold()
        for name, model, effort, _ in self.config.answer_rungs:
            result["ladder"][name] = {
                "attempts": [],
                "planned": self.config.answer_attempts,
                "complete": False,
                "provider": getattr(self.solvers, "provider", "adapter"),
                "model": model,
                "effort": effort,
            }

        settings = list(self.config.answer_rungs)
        if self.config.early_exit:
            settings.sort(key=lambda setting: setting[0] != self.config.token_rung)

        if not self.config.early_exit:
            jobs = [
                (setting, index) for setting in settings for index in range(self.config.answer_attempts)
            ]

            def collect(job):
                setting, index = job
                return setting[0], self._answer_attempt(
                    text, answer, label, setting, index
                )

            # Bound in-flight calls so a failure leaves less work to drain.
            remaining = iter(jobs)
            records = {setting[0]: {} for setting in settings}
            pending = {}
            with ThreadPoolExecutor(max_workers=self.config.solver_concurrency) as pool:
                try:
                    for _ in range(self.config.solver_concurrency):
                        job = next(remaining, None)
                        if job is not None:
                            check_stop()
                            pending[pool.submit(collect, job)] = job[1]
                    while pending:
                        check_stop()
                        finished, _ = wait(
                            pending, timeout=0.2, return_when=FIRST_COMPLETED
                        )
                        errors = []
                        for future in finished:
                            index = pending.pop(future)
                            try:
                                name, record = future.result()
                                records[name][index] = record
                                result["ladder"][name]["attempts"] = [
                                    records[name][i] for i in sorted(records[name])
                                ]
                            except Exception as error:
                                errors.append(error)
                        if errors:
                            raise errors[0]
                        for _ in finished:
                            job = next(remaining, None)
                            if job is not None:
                                check_stop()
                                pending[pool.submit(collect, job)] = job[1]
                except BaseException:
                    stop_run("SolverEvaluationInterrupted")
                    for future in pending:
                        future.cancel()
                    raise
            self._finish_answer_scoring(
                result,
                token_reward(
                    result["ladder"],
                    rungs=self.config.answer_rungs,
                    token_rung=self.config.token_rung,
                    threshold=threshold,
                    repeats=self.config.answer_attempts,
                ),
            )
            return

        for setting in settings:
            row = result["ladder"][setting[0]]
            for index in range(self.config.answer_attempts):
                row["attempts"].append(
                    self._answer_attempt(text, answer, label, setting, index)
                )
                self._update_answer_row(row)
                outcome = conclusive_token_reward(
                    result["ladder"],
                    rungs=self.config.answer_rungs,
                    token_rung=self.config.token_rung,
                    threshold=threshold,
                    repeats=self.config.answer_attempts,
                )
                if outcome is not None:
                    self._finish_answer_scoring(result, outcome)
                    return

        self._finish_answer_scoring(
            result,
            token_reward(
                result["ladder"],
                rungs=self.config.answer_rungs,
                token_rung=self.config.token_rung,
                threshold=threshold,
                repeats=self.config.answer_attempts,
            ),
        )

    def _formalize(self, text, label, result):
        attempts = result["formalization_attempts"] = []
        feedback = None
        condition = None
        for index in range(self.config.formalization_attempts):
            data = {"problem": text}
            if feedback:
                data["compiler_feedback"] = feedback
            response = self._call(
                "formalize",
                prompts.FORMALIZE,
                data,
                prompts.FORMAL_SCHEMA,
                f"{label}-formal-{index}",
            )
            attempt = {"response": response, "compiler_feedback": feedback}
            attempts.append(attempt)
            if response.get("finish_reason") == "loop_detected":
                attempt["failure_reason"] = "loop_detected"
                result["formalization_error"] = "loop_detected"
                continue
            formal = response.get("data")
            if not matches_schema(formal, prompts.FORMAL_SCHEMA):
                result["formalization_error"] = "format_failure"
                return None
            condition = formal["condition"]
            if not condition:
                break
            compiled = self.lean.compile(condition, f"{label}-condition-{index}")
            attempt["check"] = compiled
            if compiled.get("accepted"):
                break
            feedback = {
                "condition": condition,
                "status": compiled["status"],
                "error": self._proof_feedback({}, compiled)["lean_errors"],
            }
        return condition

    def _review(self, text, condition, label, result):
        response = self._call(
            "review",
            prompts.REVIEW,
            {"problem": text, "condition": condition},
            prompts.REVIEW_SCHEMA,
            f"{label}-review",
        )
        result["review"] = response
        review = response.get("data")
        if not matches_schema(review, prompts.REVIEW_SCHEMA):
            result.update(reward=None, status="review_format_failure")
            return False
        if review["validity"] == "invalid" and review["evidence"].strip():
            result.update(reward=-1, status="invalid_by_review", validity="invalid")
            return False
        if review["validity"] == "non_unique":
            result.update(
                reward=-1, status="non_unique_by_review", validity="non_unique"
            )
            return False
        if review["validity"] != "valid":
            result.update(reward=None, status="validity_unresolved")
            return False
        result["validity"] = "valid"
        if review["answer_given"]:
            result.update(reward=0, status="answer_leaked")
            return False
        if not condition:
            result.update(reward=None, status="formalization_unresolved")
            return False
        if review["faithful"] != "yes":
            result.update(reward=None, status="translation_review_rejected")
            return False
        return True

    def _certify_until_success(self, condition, solve_data, label, result):
        """Stop only after Lean accepts a complete proof of the frozen target."""
        high = {
            "attempts": [],
            "planned": self.config.certifier_attempts,
            "complete": False,
            "grading": "certifier search; not an unbiased solver pass-rate estimate",
        }
        result["ladder"][self.config.high_effort] = high
        reference = None

        feedback = None
        for index in range(self.config.certifier_attempts):
            data = dict(solve_data)
            if feedback is not None and self.config.certifier_feedback:
                data["lean_feedback"] = feedback
            response = self._call(
                "solve",
                prompts.CERTIFY,
                data,
                prompts.SOLVE_SCHEMA,
                f"{label}-score-{self.config.high_effort}-{index}",
                self.config.certifier_effort,
            )
            payload = response.get("data")
            schema_valid = matches_schema(payload, prompts.SOLVE_SCHEMA)
            attempt = {
                "response": response,
                "answer": payload["answer"] if schema_valid else None,
                "correct": None,
                "feedback_given": data.get("lean_feedback"),
            }
            high["attempts"].append(attempt)
            finish_reason = response.get("finish_reason")
            interrupted = finish_reason in {
                "loop_detected",
                "timeout",
                "tool_budget_exhausted",
            }
            check = {
                "accepted": False,
                "status": finish_reason if interrupted else "no_complete_certificate",
            }
            if not interrupted and not schema_valid and response.get("format_error"):
                check.update(
                    status="certificate_format_error", error=response["format_error"]
                )
            if not interrupted and (
                schema_valid
                and type(payload["answer"]) is int
                and isinstance(payload["proof"], str)
            ):
                check = self.lean.certify(
                    condition,
                    payload["answer"],
                    payload["proof"],
                    f"{label}-certificate-{index}",
                )
            result["reference_attempts"].append({"high_attempt": index, "check": check})
            attempt.update(
                proof_status=check["status"],
                proof_accepted=bool(check.get("accepted")),
            )
            if check.get("accepted"):
                reference = {
                    "answer": payload["answer"],
                    "high_attempt": index,
                    "certificate": check,
                }
                break
            # Keep the last Lean diagnostic across interrupted calls.
            if not interrupted:
                feedback = self._proof_feedback(payload if schema_valid else {}, check)

        high["n"] = len(high["attempts"])
        high["complete"] = high["n"] == self.config.certifier_attempts
        high["skipped_attempt_indices"] = list(
            range(high["n"], self.config.certifier_attempts)
        )
        if not high["complete"]:
            high["skip_reason"] = "complete_lean_certificate_accepted"
        for attempt in high["attempts"]:
            if reference is not None:
                attempt["correct"] = (
                    type(attempt["answer"]) is int
                    and attempt["answer"] == reference["answer"]
                )
        high["correct"] = (
            sum(attempt["correct"] for attempt in high["attempts"])
            if reference is not None
            else None
        )
        high["p"] = high["correct"] / high["n"] if reference is not None else None
        return reference

    @staticmethod
    def _proof_feedback(payload, check):
        if check["status"] == "certificate_format_error":
            return {
                "check_status": check["status"],
                "response_error": check["error"],
                "instruction": "Submit the complete answer and tactic proof in the requested structured response.",
            }
        errors = "\n".join(
            str(check[key]) for key in ("stdout", "stderr", "error") if check.get(key)
        )
        artifact = check.get("artifact")
        if artifact:
            errors = errors.replace(str(artifact), "Task.lean")
        return {
            "previous_answer": payload.get("answer"),
            "previous_proof": payload.get("proof"),
            "check_status": check["status"],
            "lean_errors": errors[-5000:],
            "instruction": "Repair only the proof and candidate answer; the Lean definition and target are frozen. A failed proof is not evidence the problem is invalid.",
        }
