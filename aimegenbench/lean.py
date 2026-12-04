"""Pinned, bounded Lean checker with a conservative generated-code contract.

The native runner is a research backend. Its syntax gate and macOS restrictions
are defense in depth, not a general security proof for arbitrary Lean programs.
"""

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
BAD = re.compile(
    r'\b(sorry|admit|sorryAx|axiom|unsafe|native_decide|run_tac|run_elab|run_cmd|elab|macro|initialize|set_option|opaque|instance|attribute|namespace|section|end|export|notation|syntax|IO|System|Lean|import|def|theorem|lemma|example|abbrev|termination_by|decreasing_by)\b|[#`"«»\u202a-\u202e\u2066-\u2069]'
)
REAL_MOD_CHECK = """
run_cmd do
  let env ← Lean.getEnv
  let some info := env.find? ``ValueAllowed | throwError "missing ValueAllowed"
  let some val := info.value? | throwError "no body"
  let isFieldMod (sub : Lean.Expr) : Bool :=
    (sub.isAppOfArity ``HMod.hMod 6 &&
      (sub.getAppArgs[0]!.isConstOf ``Real || sub.getAppArgs[0]!.isConstOf ``Rat)) ||
    (sub.isAppOfArity ``Mod.mod 4 &&
      (sub.getAppArgs[0]!.isConstOf ``Real || sub.getAppArgs[0]!.isConstOf ``Rat))
  if (val.find? isFieldMod).isSome then
    throwError "REAL_MOD_FORBIDDEN: modulo operator (%) applied at Real or Rat type (which is identically 0 for nonzero divisor in a Field); compute modulo on ℕ or ℤ before casting to ℝ, e.g. ((N % 1000 : ℕ) : ℝ)."
"""


def uncomment(s):
    out = []
    i = 0
    depth = 0
    while i < len(s):
        if s[i : i + 2] == "/-":
            depth += 1
            i += 2
            continue
        if depth and s[i : i + 2] == "-/":
            depth -= 1
            i += 2
            out.append(" ")
            continue
        if depth:
            i += 1
            continue
        if s[i : i + 2] == "--":
            j = s.find("\n", i)
            i = len(s) if j < 0 else j
            continue
        out.append(s[i])
        i += 1
    if depth:
        raise ValueError("Unclosed Lean comment")
    return "".join(out)


def vet(s, proof=False):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("Missing Lean fragment")
    s = uncomment(s).strip()
    if len(s) > (60000 if proof else 30000) or BAD.search(s):
        raise ValueError("Unsupported Lean construct")
    if proof:
        if not re.match(r"^by\b", s):
            raise ValueError("Expected tactic proof beginning with by")
    elif re.search(r"\b(by|open|noncomputable)\b", s):
        raise ValueError(
            "Condition must be a mathematical term, not declarations/tactics"
        )
    return s


def bare_answer_condition(condition):
    """A bare numerical answer makes the downstream solver task vacuous/easy.

    This narrow deterministic guard is not a semantic equivalence checker.
    Arithmetic expressions such as 2+3 remain legitimate unsolved tasks.
    """
    s = uncomment(condition).strip()
    literal = r"\(?\s*-?\d+\s*(?::\s*ℝ)?\s*\)?"
    return bool(
        re.fullmatch(r"value\s*=\s*" + literal, s)
        or re.fullmatch(literal + r"\s*=\s*value", s)
    )


def definition(condition):
    return (
        "import Mathlib\nopen scoped BigOperators\nnoncomputable section\ndef ValueAllowed (value : ℝ) : Prop :=\n  "
        + vet(condition)
        + "\n"
    )


def certificate_source(condition, answer, proof):
    if type(answer) is not int:
        raise ValueError("Expected an explicit integer")
    return (
        definition(condition)
        + f"\ntheorem certified : ValueAllowed ({answer} : ℝ) ∧ ∀ value : ℝ, ValueAllowed value → value = ({answer} : ℝ) := "
        + vet(proof, True)
        + "\n#print axioms certified\n"
    )


def axioms_ok(text, name):
    if "sorryAx" in text:
        return False
    if f"'{name}' does not depend on any axioms" in text:
        return True
    match = re.search(
        r"'" + re.escape(name) + r"' depends on axioms: \[([^\]]*)\]", text, re.S
    )
    return (
        bool(match)
        and {s.strip() for s in match[1].split(",") if s.strip()} <= ALLOWED_AXIOMS
    )


class LeanRunner:
    def __init__(
        self,
        mathlib,
        elan_home,
        output,
        timeout=45,
        max_rec_depth=10000,
        max_heartbeats=2000000,
        allow_unisolated=False,
        secret_paths=(),
    ):
        self.mathlib = Path(mathlib).resolve()
        self.elan_home = Path(elan_home).resolve()
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.depth = max_rec_depth
        self.beats = max_heartbeats
        memory_limit = os.environ.get("MATHBENCH_SCRATCH_LEAN_MEMORY_MB")
        if memory_limit is not None and (
            not memory_limit.isdecimal() or int(memory_limit) < 1
        ):
            raise ValueError("Scratch Lean memory limit must be a positive integer")
        self.scratch_memory_mb = int(memory_limit) if memory_limit is not None else None
        self.allow_unisolated = allow_unisolated
        self.secret_paths = [str(Path(p).resolve()) for p in secret_paths]
        if not (self.mathlib / "lean-toolchain").exists():
            raise ValueError("Missing pinned mathlib project")
        self.version = (self.mathlib / "lean-toolchain").read_text().strip()
        if self.version != "leanprover/lean4:v4.19.0":
            raise ValueError("This evaluator requires Lean 4.19.0")
        self.binary = self.elan_home / "toolchains/leanprover--lean4---v4.19.0/bin/lean"
        if not self.binary.exists():
            raise ValueError("Missing pinned Lean executable")
        self.libraries = [
            *sorted((self.mathlib / ".lake/packages").glob("*/.lake/build/lib/lean")),
            self.mathlib / ".lake/build/lib/lean",
        ]
        if not (self.libraries[-1] / "Mathlib.olean").exists():
            raise ValueError(
                "Mathlib must already be built; evaluation never downloads or updates packages"
            )
        self.lean_path = os.pathsep.join(map(str, self.libraries))
        source = self.mathlib / "Mathlib"
        self.mathlib_source = source.resolve() if source.is_dir() else None
        if not shutil.which("sandbox-exec") and not allow_unisolated:
            raise ValueError(
                "No native isolation backend; provide an isolated environment and explicitly allow the native runner"
            )

    def _command(self):
        return [
            str(self.binary),
            f"-DmaxHeartbeats={self.beats}",
            f"-DmaxRecDepth={self.depth}",
        ]

    @property
    def scratch_read_paths(self):
        """Read-only sandbox paths for the scratch launcher and source search."""
        paths = [self.binary.parent.parent, *self.libraries]
        if self.mathlib_source is not None:
            paths.append(self.mathlib_source)
        return paths

    def prepare_scratch(self, workspace):
        """Install the pinned Lean launcher in a disposable workspace."""
        workspace = Path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        launcher = workspace / "lean-check"
        command = self._command()
        if self.scratch_memory_mb is not None:
            command.extend(["-M", str(self.scratch_memory_mb)])
        with launcher.open("x") as file:
            file.write(
                "#!/bin/sh\n"
                f"export LEAN_PATH={shlex.quote(self.lean_path)}\n"
                f'exec {shlex.join(command)} "$@"\n'
            )
        launcher.chmod(0o700)
        return launcher

    def check_source(self, source, label, name):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
            raise ValueError("Unsafe artifact label")
        job = self.output / label
        job.mkdir(exist_ok=True)
        path = job / "Task.lean"
        path.write_text(source)
        digest = hashlib.sha256(source.encode()).hexdigest()
        env = {
            k: v
            for k, v in os.environ.items()
            if not any(s in k.upper() for s in ["KEY", "TOKEN", "SECRET", "PASSWORD"])
        }
        env.update(
            ELAN_HOME=str(self.elan_home),
            PATH=str(self.elan_home / "bin")
            + os.pathsep
            + env.get("PATH", "/usr/bin:/bin"),
        )
        env["LEAN_PATH"] = self.lean_path
        cmd = [*self._command(), str(path)]
        isolated = bool(shutil.which("sandbox-exec"))
        if isolated:
            private = [
                *self.secret_paths,
                *[
                    str(Path.home() / s)
                    for s in [
                        ".ssh",
                        ".aws",
                        ".codex",
                        ".cursor",
                        ".gemini",
                        ".antigravity",
                        ".antigravity-ide",
                    ]
                ],
            ]
            profile = (
                "(version 1)(allow default)(deny network*)(deny file-write* (require-not (subpath "
                + json.dumps(str(job))
                + ")))(deny file-read* "
                + " ".join("(subpath " + json.dumps(s) + ")" for s in private)
                + ")"
            )
            cmd = ["/usr/bin/sandbox-exec", "-p", profile, *cmd]
        start = time.monotonic()
        with (
            (job / "stdout.txt").open("w") as out,
            (job / "stderr.txt").open("w") as err,
        ):
            p = subprocess.Popen(
                cmd,
                cwd=self.mathlib,
                env=env,
                stdout=out,
                stderr=err,
                text=True,
                start_new_session=True,
            )
            try:
                code = p.wait(timeout=self.timeout)
                status = "compiled" if code == 0 else "lean_error"
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                code = None
                status = "timeout"
        stdout = (job / "stdout.txt").read_text()
        stderr = (job / "stderr.txt").read_text()
        stable = hashlib.sha256(path.read_bytes()).hexdigest() == digest
        result = {
            "status": status,
            "exit_code": code,
            "stdout": stdout[-20000:],
            "stderr": stderr[-4000:],
            "source_sha256": digest,
            "statement_unchanged": stable,
            "accepted": status == "compiled" and stable and axioms_ok(stdout, name),
            "isolation": (
                "macOS sandbox-exec"
                if isolated
                else "explicitly unisolated research runner"
            ),
            "seconds": round(time.monotonic() - start, 3),
            "lean_version": self.version,
            "artifact": str(path),
        }
        (job / "check.json").write_text(json.dumps(result, indent=2))
        return result

    def compile(self, condition, label):
        try:
            source = (
                definition(condition)
                + "#check ValueAllowed\n#print axioms ValueAllowed\n"
                + REAL_MOD_CHECK
            )
        except ValueError as e:
            return {
                "status": "unsupported_condition",
                "accepted": False,
                "error": str(e),
            }
        return self.check_source(source, label, "ValueAllowed")

    def certify(self, condition, answer, proof, label):
        try:
            source = certificate_source(condition, answer, proof) + REAL_MOD_CHECK
        except ValueError as e:
            return {
                "status": "unsupported_certificate",
                "accepted": False,
                "error": str(e),
            }
        return self.check_source(source, label, "certified")
