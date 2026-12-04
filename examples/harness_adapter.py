"""Example subprocess bridge. The command can call an API or a local harness."""

import json
import os
import shlex
import subprocess

from aimegenbench.lean import LeanRunner
from aimegenbench.provider import ProviderError


class JsonHarness:
    provider = "json-subprocess"

    def __init__(self, command, timeout=300):
        self.command = tuple(command)
        self.timeout = timeout

    def invoke(self, operation, **params):
        try:
            response = subprocess.run(
                self.command,
                input=json.dumps({"operation": operation, "params": params}),
                capture_output=True,
                text=True,
                check=True,
                timeout=self.timeout,
            )
            return json.loads(response.stdout)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            raise ProviderError(f"Adapter operation {operation} failed") from error

    def complete(self, **params):
        return self.invoke("complete", **params)

    def solve(self, **params):
        return self.invoke("solve", **params)

    def embed(self, text, model, label):
        return self.invoke("embed", text=text, model=model, label=label)

    def generate(self, **params):
        return self.invoke("generate", **params)


def build(*, config, output):
    client = JsonHarness(shlex.split(os.environ["AIMEGENBENCH_HARNESS"]))
    lean = LeanRunner(
        os.environ["AIMEGENBENCH_MATHLIB"],
        os.environ["AIMEGENBENCH_ELAN"],
        output / "lean",
        45,
        10000,
        2000000,
    )
    return {
        "judges": client,
        "solvers": client,
        "embeddings": client,
        "generator": client.generate,
        "lean": lean,
    }
