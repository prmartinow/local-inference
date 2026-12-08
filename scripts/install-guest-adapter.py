#!/usr/bin/env python3
"""Stage, activate or roll back the private guest's single model-client Compose service."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import urlsplit


HEADER = re.compile(r"^  model-client:\s*(?:#.*)?$", re.MULTILINE)
NEXT = re.compile(r"^(?:  [\w.-]+:|[^\s#])", re.MULTILINE)
FILES = {
    "memory_relay.py": "src/local_inference/memory_relay.py",
    "memory_status.py": "src/local_inference/memory_status.py",
    "probe-memory-inference.py": "scripts/probe-memory-inference.py",
}


def replace_file(path, data):
    # Preserve the deployment owner's file mode and ownership during an atomic switch.
    previous = path.stat() if path.exists() else None
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            if previous:
                os.fchmod(out.fileno(), previous.st_mode & 0o777)
                os.fchown(out.fileno(), previous.st_uid, previous.st_gid)
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def service_block(compose):
    header = HEADER.search(compose)
    if not header:
        raise ValueError("model-client service missing")
    end = NEXT.search(compose, header.end())
    return compose[header.start():end.start() if end else len(compose)]


def stage(root, state):
    payload = {name: (root / path).read_bytes() for name, path in FILES.items()}
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
    digest = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    release = state / "releases" / digest
    release.mkdir(parents=True, exist_ok=True)
    for name, content in payload.items():
        dest = release / name
        if not dest.exists():
            replace_file(dest, content)
            dest.chmod(0o444)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digests[name]:
            raise RuntimeError("Staged artifact failed checksum: " + name)
    return digest


def mount_block(original, digest, upstream):
    # Modify only the known unmodified baseline block. Rollback retains that exact text.
    old = "      - ./model_client.py:/service/model_client.py:ro"
    if original.count(old) != 1 or "    environment:" in original:
        raise ValueError("Unexpected baseline model-client mounts or environment")
    parsed = urlsplit(upstream)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.path not in ("", "/")
            or parsed.username or parsed.password or parsed.query or parsed.fragment or "$" in upstream):
        raise ValueError("Expected the existing private HTTPS relay origin")
    target = "./.local-inference-adapter/releases/" + digest
    mounts = "\n".join(f"      - {target}/{src}:/service/{dest}:ro" for src, dest in (
        ("memory_relay.py", "model_client.py"), ("memory_status.py", "memory_status.py"),
        ("probe-memory-inference.py", "probe-memory-inference.py")))
    return original.replace("    volumes:\n", '    environment:\n      LOCAL_INFERENCE_GUEST_UPSTREAM: '
                            + json.dumps(upstream) + "\n    volumes:\n").replace(old, mounts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "activate", "rollback"))
    parser.add_argument("--agents", type=Path, required=True, help="Guest platform/agents deployment directory")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--upstream", help="Existing HTTPS relay origin (activation only)")
    args = parser.parse_args()
    state = args.agents / ".local-inference-adapter"
    state.mkdir(mode=0o700, exist_ok=True)
    with (state / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action != "rollback":
            digest = stage(args.source, state)
            print("Guest adapter content SHA-256", digest, flush=True)
            if args.action == "stage":
                return
        path = args.agents / "compose.yaml"
        compose = path.read_text()
        current = service_block(compose)
        record_path = state / "activation.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        wrapper = [str(args.agents.parent / "compose.sh"), "agents"]
        up = wrapper + ["up", "-d", "--no-deps", "--force-recreate", "--no-build", "--pull", "never", "model-client"]
        pending = state / "pending.json"
        if pending.exists():
            interrupted = json.loads(pending.read_text())
            if current == interrupted["to"] and (not record or current != record["current"]):
                replace_file(path, compose.replace(current, interrupted["from"], 1).encode())
                subprocess.run(up, check=True)
                compose = path.read_text()
                current = service_block(compose)
            if current not in (interrupted["from"], interrupted["to"]):
                raise ValueError("Unexpected configuration after interrupted guest activation")
            pending.unlink()
        if record and current != record["current"]:
            raise ValueError("Current model-client configuration differs from the saved activation")
        if args.action == "rollback":
            if not record or not record["previous"]:
                raise ValueError("There is no guest adapter activation to roll back")
            updated = record["previous"]
        else:
            if not args.upstream:
                parser.error("--upstream is required for activation")
            original = record["original"] if record else current
            updated = mount_block(original, digest, args.upstream)
        if updated == current and args.action == "activate":
            subprocess.run(wrapper + ["exec", "-T", "model-client", "/app/api/.venv/bin/python", "/service/memory_status.py",
                                     "--guest-base", "http://127.0.0.1:8000"], check=True)
            return
        next_state = {
            "original": record["original"] if record else current, "current": updated,
            "previous": current if args.action == "activate" else None,
        }
        # The receipt is written before activating the Compose change. Both blocks survive an interrupted rollout.
        replace_file(pending, json.dumps({"from": current, "to": updated}).encode())
        replace_file(path, compose.replace(current, updated, 1).encode())
        try:
            subprocess.run(wrapper + ["config", "--quiet"], check=True)
            subprocess.run(up, check=True)
            if args.action == "activate":
                check = wrapper + ["exec", "-T", "model-client", "/app/api/.venv/bin/python", "/service/memory_status.py",
                                   "--guest-base", "http://127.0.0.1:8000"]
                for attempt in range(10):
                    if subprocess.run(check).returncode == 0:
                        break
                    if attempt < 9:
                        time.sleep(1)
                else:
                    raise RuntimeError("Guest readiness failed after activation")
            replace_file(record_path, json.dumps(next_state).encode())
            pending.unlink()
        except BaseException:
            if service_block(path.read_text()) != updated:
                raise RuntimeError("Concurrent compose edit; see pending.json for the saved blocks")
            replace_file(path, path.read_text().replace(updated, current, 1).encode())
            subprocess.run(up, check=True)
            pending.unlink()
            raise


if __name__ == "__main__":
    main()
