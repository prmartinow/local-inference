#!/usr/bin/env python3
"""Stage, activate or roll back a private guest model-client or Hindsight startup hook."""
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


NEXT = re.compile(r"^(?:  [\w.-]+:|[^\s#])", re.MULTILINE)
ADAPTER_FILES = {
    "memory_relay.py": "src/local_inference/memory_relay.py",
    "memory_status.py": "src/local_inference/memory_status.py",
    "probe-memory-inference.py": "scripts/probe-memory-inference.py",
}

HINDSIGHT_FILES = {name: "scripts/" + name for name in ("check-memory-space.py", "hindsight-space-entrypoint.py")}
HINDSIGHT_BASE_MOUNT = "      - ./hindsight_start.py:/service/hindsight_start.py:ro"
HINDSIGHT_MOUNTS = re.compile(
    r"^      - \./\.local-inference-hindsight/releases/([0-9a-f]{64})/hindsight-space-entrypoint\.py:"
    r"/service/hindsight_start\.py:ro\n      - \./hindsight_start\.py:/service/original_hindsight_start\.py:ro\n"
    r"      - \./\.local-inference-hindsight/releases/\1/check-memory-space\.py:/service/check-memory-space\.py:ro$",
    re.MULTILINE,
)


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


def section(compose, service):
    header = re.search(r"^  " + re.escape(service) + r":[ \t]*(?:#.*)?$", compose, re.MULTILINE)
    if not header:
        raise ValueError(f"{service} service missing")
    end = NEXT.search(compose, header.end())
    return compose[header.start():end.start() if end else len(compose)]


def service_block(compose, service):
    block = section(compose, service)
    if service == "model-client":
        return block
    # Persist only the mount declarations. Hindsight's service environment can contain credentials.
    mounted = HINDSIGHT_MOUNTS.search(block)
    if mounted:
        return mounted.group()
    if block.count(HINDSIGHT_BASE_MOUNT) == 1:
        return HINDSIGHT_BASE_MOUNT
    raise ValueError("Unrecognized Hindsight entrypoint mount")


def changed_compose(compose, service, old, updated):
    block = section(compose, service)
    if old != service_block(compose, service):
        raise ValueError(f"Concurrent {service} edit")
    return compose.replace(block, block.replace(old, updated, 1), 1)


def stage(root, state, files):
    payload = {name: (root / path).read_bytes() for name, path in files.items()}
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
    parser.add_argument("--service", choices=("model-client", "hindsight"), default="model-client")
    parser.add_argument("--agents", type=Path, required=True, help="Guest platform/agents deployment directory")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--upstream", help="Existing HTTPS relay origin (activation only)")
    args = parser.parse_args()
    adapter_state = args.agents / ".local-inference-adapter"
    adapter_state.mkdir(mode=0o700, exist_ok=True)
    service = args.service
    state = adapter_state if service == "model-client" else args.agents / ".local-inference-hindsight"
    state.mkdir(mode=0o700, exist_ok=True)
    with (adapter_state / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action != "rollback":
            digest = stage(args.source, state, ADAPTER_FILES if service == "model-client" else HINDSIGHT_FILES)
            print(f"Guest {service} content SHA-256", digest, flush=True)
            if args.action == "stage":
                return
        path = args.agents / "compose.yaml"
        compose = path.read_text()
        current = service_block(compose, service)
        record_path = state / "activation.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        wrapper = [str(args.agents.parent / "compose.sh"), "agents"]
        up = wrapper + ["up", "-d", "--no-deps", "--force-recreate", "--no-build", "--pull", "never", service]
        python = wrapper + ["exec", "-T", service, "/app/api/.venv/bin/python"]
        if service == "hindsight":
            check = python + ["-c", "import json,sys; from urllib.request import urlopen; "
                               "sys.exit(json.load(urlopen('http://127.0.0.1:8888/health',timeout=2))"
                               ".get('status')!='healthy')"]
        else:
            check = python + ["/service/memory_status.py", "--guest-base", "http://127.0.0.1:8000"]
        pending = state / "pending.json"
        if pending.exists():
            interrupted = json.loads(pending.read_text())
            if current == interrupted["to"] and (not record or current != record["current"]):
                replace_file(path, changed_compose(compose, service, current, interrupted["from"]).encode())
                subprocess.run(up, check=True)
                compose = path.read_text()
                current = service_block(compose, service)
            if current not in (interrupted["from"], interrupted["to"]):
                raise ValueError("Unexpected configuration after interrupted guest activation")
            pending.unlink()
        if record and current != record["current"]:
            raise ValueError("Current model-client configuration differs from the saved activation")
        if args.action == "rollback":
            if not record or not record["previous"]:
                raise ValueError("There is no guest adapter activation to roll back")
            updated = record["previous"]
        elif service == "hindsight":
            original = record["original"] if record else current
            if original != HINDSIGHT_BASE_MOUNT:
                raise ValueError("Hindsight baseline must retain its original entrypoint")
            target = ".local-inference-hindsight/releases/" + digest
            updated = (f"      - ./{target}/hindsight-space-entrypoint.py:/service/hindsight_start.py:ro\n"
                       "      - ./hindsight_start.py:/service/original_hindsight_start.py:ro\n"
                       f"      - ./{target}/check-memory-space.py:/service/check-memory-space.py:ro")
            # Verify against the live process configuration and real database before disrupting service.
            preflight = state / "releases" / digest / "check-memory-space.py"
            subprocess.run(python + ["-"], input=preflight.read_bytes(), check=True)
        else:
            if not args.upstream:
                parser.error("--upstream is required for activation")
            original = record["original"] if record else current
            updated = mount_block(original, digest, args.upstream)
        if updated == current and args.action == "activate":
            subprocess.run(check, check=True)
            return
        next_state = {
            "original": record["original"] if record else current, "current": updated,
            "previous": current if args.action == "activate" else None,
        }
        # The receipt is written before activating the Compose change. Both blocks survive an interrupted rollout.
        replace_file(pending, json.dumps({"from": current, "to": updated}).encode())
        replace_file(path, changed_compose(compose, service, current, updated).encode())
        try:
            subprocess.run(wrapper + ["config", "--quiet"], check=True)
            subprocess.run(up, check=True)
            if args.action == "activate" or service == "hindsight":
                attempts = 90 if service == "hindsight" else 10
                for attempt in range(attempts):
                    if subprocess.run(check).returncode == 0:
                        break
                    if attempt + 1 < attempts:
                        time.sleep(1)
                else:
                    raise RuntimeError("Guest readiness failed after activation")
            replace_file(record_path, json.dumps(next_state).encode())
            pending.unlink()
        except BaseException:
            if service_block(path.read_text(), service) != updated:
                raise RuntimeError("Concurrent compose edit; see pending.json for the saved blocks")
            replace_file(path, changed_compose(path.read_text(), service, updated, current).encode())
            subprocess.run(up, check=True)
            pending.unlink()
            raise


if __name__ == "__main__":
    main()
