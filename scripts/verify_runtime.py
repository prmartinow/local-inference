#!/usr/bin/env python3
"""Verify the provisioned runtimes and memory weights against the staged release."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

CONFIG = Path(__file__).resolve().parents[1] / "config"
INSPECT = """import json, sys
from importlib.metadata import version
print(json.dumps(dict(python=sys.version.split()[0], packages={n: version(n) for n in sys.argv[1:]})))"""


def main():
    spec = json.loads((CONFIG / "runtime-versions.json").read_text())
    programs = {"general": Path(os.environ["LOCAL_INFERENCE_VENV"]) / "bin/python",
                "decision": os.environ["LOCAL_INFERENCE_DECISION_PYTHON"],
                "adapter": os.environ["LOCAL_INFERENCE_API_PYTHON"]}
    for role, exe in programs.items():
        env = dict(os.environ, PYTHONPATH=os.environ["LOCAL_INFERENCE_DECISION_PACKAGE"] if role == "decision" else "")
        actual = subprocess.check_output([exe, "-c", INSPECT, *spec[role]["packages"]], text=True, env=env)
        if json.loads(actual) != spec[role]:
            raise SystemExit(f"{role} runtime differs from runtime-versions.json: {actual.strip()}")
        print(f"{role} runtime verified")
    version = subprocess.check_output([os.environ["LOCAL_INFERENCE_LLAMA_SERVER"], "--version"],
                                      stderr=subprocess.STDOUT, text=True)
    if spec["llama_build"] not in version:
        raise SystemExit("llama.cpp build mismatch")
    models = Path(os.environ["LOCAL_INFERENCE_DATA_ROOT"]) / "models"
    for entry in (CONFIG / "memory-weights.sha256").read_text().splitlines():
        expected, name = entry.split(maxsplit=1)
        if name.endswith(".gguf") and not Path(os.environ["LOCAL_INFERENCE_NEMOTRON_GGUF"]).samefile(models / name):
            raise SystemExit("configured Nemotron checkpoint differs from manifest")
        with (models / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise SystemExit(f"weight digest mismatch: {name}")
        print(f"verified {name}")


if __name__ == "__main__":
    main()
