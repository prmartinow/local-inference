#!/usr/bin/env python3
"""Start isolated transient units and real weights. Verify a general API restart and a failed worker."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from local_inference.memory_status import capability_status

spec = spec_from_file_location("smoke", ROOT / "scripts/probe-memory-inference.py")
smoke = module_from_spec(spec)
spec.loader.exec_module(smoke)


def command(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def ports():
    with ExitStack() as stack:
        values = {}
        for role in ["general", "embeddings", "llama", "decision", "relay", "guest"]:
            s = stack.enter_context(socket.socket())
            s.bind(("127.0.0.1", 0))
            values[role] = s.getsockname()[1]
        return values


def certificates(path):
    def openssl(*args):
        command("openssl", *args, cwd=path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    key_opts = ("-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes")
    openssl("req", "-x509", *key_opts, "-days", "1", "-subj", "/CN=rehearsal",
            "-keyout", "ca.key", "-out", "ca.crt")
    for role, usage in (("server", "serverAuth"), ("client", "clientAuth")):
        (path / "extensions").write_text(f"extendedKeyUsage={usage}\nsubjectAltName=IP:127.0.0.1\n")
        openssl("req", *key_opts, "-subj", "/CN=" + role, "-keyout", role + ".key", "-out", role + ".csr")
        openssl("x509", "-req", "-days", "1", "-in", role + ".csr", "-CA", "ca.crt", "-CAkey", "ca.key",
                "-CAcreateserial", "-extfile", "extensions", "-out", role + ".crt")


def run():
    required = ("LOCAL_INFERENCE_DATA_ROOT", "LOCAL_INFERENCE_DECISION_PYTHON", "LOCAL_INFERENCE_DECISION_PACKAGE",
                "LOCAL_INFERENCE_API_PYTHON", "LOCAL_INFERENCE_LLAMA_SERVER", "LOCAL_INFERENCE_NEMOTRON_GGUF")
    env = {name: os.environ[name] for name in required}
    if "LOCAL_INFERENCE_VENV" in os.environ:
        env["LOCAL_INFERENCE_VENV"] = os.environ["LOCAL_INFERENCE_VENV"]
    p = ports()
    url = {role: f"http://127.0.0.1:{port}" for role, port in p.items()}
    for role in ("embeddings", "llama", "decision", "relay", "guest"):
        env["LOCAL_INFERENCE_" + role.upper() + "_PORT"] = str(p[role])
    prefix = "li-rehearsal-" + secrets.token_hex(4)
    units = []
    def unit(name):
        return prefix + "-" + name + ".service"
    def start(name, cmd, extra=None, deps=()):
        args = ["systemd-run", "--user", "--quiet", "--collect", "--unit=" + unit(name), "-p", "CPUWeight=10",
                "-p", "CPUQuota=200%"]
        for dep in deps:
            args += ["-p", "Requires=" + unit(dep), "-p", "After=" + unit(dep)]
        args.extend("--setenv=" + k + "=" + v for k,v in (env | (extra or {})).items())
        command(*args, *map(str, cmd))
        units.append(unit(name))

    def pid(name):
        return int(command("systemctl", "--user", "show", unit(name), "-p", "MainPID", "--value",
                           capture_output=True, text=True).stdout)

    def verify():
        local = capability_status(url["embeddings"], url["decision"])
        guest = capability_status(url["guest"], url["guest"])
        if not (all(local.values()) and local == guest):
            raise RuntimeError(f"Capability mismatch: {local}, {guest}")
        with ThreadPoolExecutor(max_workers=2) as pool:
            direct = pool.submit(smoke.probe, url["embeddings"], url["decision"], decision_key=test_key)
            forwarded = pool.submit(smoke.probe, url["guest"], url["guest"])
            receipt = direct.result()
            if receipt != forwarded.result():
                raise RuntimeError("RPC and guest results differ")
            return receipt

    def general_ready():
        try:
            with urlopen(url["general"] + "/healthz", timeout=2) as response:
                return json.load(response)["ok"]
        except OSError:
            return False

    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        path = Path(tmp)
        certificates(path)
        key_file = path / "test-key"
        test_key = secrets.token_urlsafe(24)
        key_file.write_text(test_key)
        env.update(LOCAL_INFERENCE_PORT=str(p["general"]), LOCAL_INFERENCE_LLAMA_THREADS="2",
                   HINDSIGHT_CPU_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                   BAOMU_MODEL_TLS=tmp, MODEL_KEY_FILE=str(key_file), LOCAL_INFERENCE_RELAY_BIND="127.0.0.1",
                   LOCAL_INFERENCE_RELAY_GUEST="127.0.0.1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        try:
            command_path = ROOT / "scripts/run_memory_service.sh"
            start("general", [ROOT / "scripts/run_inference_service.sh"])
            start("llama", [command_path, "llama"])
            start("embeddings", [command_path, "embeddings"], deps=["llama"])
            start("decision", [command_path, "decision"], {"HINDSIGHT_API_DECISION_MODEL_API_KEY": test_key})
            start("relay", [command_path, "relay"])
            start("guest", [command_path, "relay"], {
                "LOCAL_INFERENCE_GUEST_UPSTREAM": f"https://127.0.0.1:{p['relay']}",
                "LOCAL_INFERENCE_GUEST_TLS": tmp, "LOCAL_INFERENCE_GUEST_BIND": "127.0.0.1"})
            # This unit represents the verified Hindsight inference dependencies; it starts no external provider.
            start("memory-client", ["/usr/bin/sleep", "infinity"], deps=["embeddings", "decision"])
            deadline = time.monotonic() + 180
            while not (general_ready() and all(capability_status(url["guest"], url["guest"]).values())):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Isolated services did not become ready: " + prefix)
                time.sleep(1)
            before = {name: pid(name) for name in ["general", "decision", "llama", "embeddings", "guest",
                                                    "relay", "memory-client"]}
            first = verify()
            command("systemctl", "--user", "restart", unit("general"))
            second = verify()
            deadline = time.monotonic() + 60
            while not general_ready():
                if time.monotonic() >= deadline:
                    raise RuntimeError("General API did not recover")
                time.sleep(.25)
            after = {name: pid(name) for name in before}
            if (first != second or before["general"] == after["general"] or
                    any(after[n] != before[n] or not after[n] for n in before if n != "general")):
                raise RuntimeError("Memory path changed during the isolated general restart")
            command("systemctl", "--user", "stop", unit("decision"))
            degraded = capability_status(url["guest"], url["guest"])
            if degraded != {"embeddings": True, "decision": False, "rerank": False}:
                raise RuntimeError(f"Wrong degraded readiness: {degraded}")
            print(json.dumps({"before": before, "after": after, "direct_and_guest_smoke": first,
                              "guest_with_decision_stopped": degraded}, sort_keys=True))
        finally:
            if units:
                subprocess.run(["systemctl", "--user", "stop", *reversed(units)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    run()
