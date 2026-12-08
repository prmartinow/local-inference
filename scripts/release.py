#!/usr/bin/env python3
"""Stage committed source, atomically select a release and install the user units."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from uuid import uuid4

ROOT = Path.home() / ".local/share/local-inference-deploy"
UNITS = Path.home() / ".config/systemd/user"
REPO = Path(__file__).resolve().parents[1]
SERVICES = ("hindsight-models.service", "nemotron-embeddings.service", "nemotron-llama.service")
MANAGED = (*SERVICES, "local-inference.service", "local-inference.service.d/99-versioned-release.conf",
           "local-inference-memory.target", "local-inference-memory-relay.service")


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def atomic_link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}-{uuid4().hex}")
    temp.symlink_to(target)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def stage(root, repo, revision):
    sha = subprocess.check_output(["git", "-C", repo, "rev-parse", "--verify", "--end-of-options",
                                   f"{revision}^{{commit}}"], text=True).strip()
    releases = root / "releases"
    releases.mkdir(exist_ok=True)
    dest = releases / sha
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=releases) as work:
            folder = Path(work) / "tree"
            folder.mkdir()
            archive = Path(work) / "source.tar"
            subprocess.run(["git", "-C", repo, "archive", "-o", archive, sha], check=True)
            with tarfile.open(archive) as tar:
                tar.extractall(folder, filter="data")
            (folder / "RELEASE").write_text(sha + "\n")
            # Service code and the revision marker stay read-only across activation.
            # Writable caches and runtime state belong outside the release.
            for path in folder.rglob("*"):
                if not path.is_symlink():
                    path.chmod(path.stat().st_mode & 0o555)
            folder.rename(dest)
            dest.chmod(0o555)
    if (dest / "RELEASE").read_text().strip() != sha:
        raise ValueError(f"release marker mismatch at {dest}")
    return sha


def select(root, revision):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("select requires the full staged commit ID")
    dest = root / "releases" / revision
    if (dest / "RELEASE").read_text().strip() != revision:
        raise ValueError("release marker mismatch")
    current = root / "current"
    if current.is_symlink():
        old = current.readlink()
        if old == Path("releases") / revision:
            return
        atomic_link(root / "previous", old)
    atomic_link(current, Path("releases") / revision)


# The pre-release deployment mixed tracked code with four model-worker modules
# present only in the working tree. Capture its runnable inputs explicitly.
LEGACY_INPUTS = (
    "src/local_inference/__init__.py", "src/local_inference/inference.py",
    "src/local_inference/hindsight_models.py", "src/local_inference/hindsight_readiness.py",
    "src/local_inference/nemotron_embeddings.py", "src/local_inference/memory_relay.py",
    "scripts/run_inference_service.sh", "scripts/run_with_cpu_thread_guard.sh",
    "scripts/init_inference_venv.sh", "requirements.txt", "docs/LOCAL_INFERENCE.md",
)


def freeze_legacy(root, original, checkout):
    """Make an independent restore-units bundle before changing the old checkout."""
    checkout = checkout.resolve(strict=True)
    records = json.loads((original / "units.json").read_text())
    known = {*MANAGED, *(name + ".d/90-local-inference.conf" for name in SERVICES)}
    if not records or not set(records) <= known:
        raise ValueError("Unrecognized legacy unit records")
    prefixes = [str(checkout)]
    if checkout.is_relative_to(Path.home()):
        prefixes.append("%h/" + checkout.relative_to(Path.home()).as_posix())
    pattern = re.compile(r"(?<![\w./-])(?:" + "|".join(map(re.escape, prefixes)) + r")(?=/|[\s\"']|$)")
    backups = root / "unit-backups"
    backups.mkdir(mode=0o700, exist_ok=True)
    bundle = Path(tempfile.mkdtemp(prefix="frozen-legacy-", dir=backups)).absolute()
    tree = bundle / "runtime"
    # Substituted paths appear in systemd executable argument lists and specifiers.
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", str(tree)):
        bundle.rmdir()
        raise ValueError("Frozen runtime location must be a plain absolute systemd path")
    try:
        for name in LEGACY_INPUTS:
            source = (checkout / name).resolve(strict=True)
            if not source.is_relative_to(checkout) or not source.is_file():
                raise ValueError(f"Unexpected legacy runtime input: {name}")
            dest = tree / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            dest.chmod(0o500 if os.access(source, os.X_OK) else 0o400)

        frozen = {}
        for name, state in records.items():
            if state == "missing":
                frozen[name] = "missing"
                continue
            if state == "file":
                source = original / name
                if source.is_symlink():
                    raise ValueError(f"Expected regular backup file: {name}")
            elif isinstance(state, dict) and "symlink" in state:
                source = Path(state["symlink"]).resolve(strict=True)
                if source != checkout / "systemd/user" / name:
                    raise ValueError(f"Unrecognized legacy symlink target for {name}")
            else:
                raise ValueError(f"Invalid record for {name}")
            # Copy the unit text only. Credentials and EnvironmentFile contents
            # remain provisioned by the host just as they were before cutover.
            contents = pattern.sub(lambda match: str(tree), source.read_text())
            dest = bundle / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(contents)
            dest.chmod(source.stat().st_mode & 0o777)
            frozen[name] = "file"

        (bundle / "units.json").write_text(json.dumps(frozen, sort_keys=True))
        sha = {}
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                with path.open("rb") as stream:
                    sha[path.relative_to(bundle).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
        (bundle / "frozen-sha256.json").write_text(json.dumps(sha, indent=2) + "\n")
        return bundle
    except BaseException:
        shutil.rmtree(bundle)
        raise


def verify_frozen(backup):
    manifest = backup / "frozen-sha256.json"
    if manifest.exists():
        for name, expected in json.loads(manifest.read_text()).items():
            with (backup / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Frozen rollback artifact has changed: {name}")


def restore(backup, unit_dir):
    verify_frozen(backup)
    records = json.loads((backup / "units.json").read_text())
    for name, state in records.items():
        path = unit_dir / name
        if state == "missing":
            path.unlink(missing_ok=True)
        elif state == "file":
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
                temp = Path(t.name)
            shutil.copy2(backup / name, temp)
            temp.replace(path)
        else:
            atomic_link(path, state["symlink"])


def install(root, unit_dir):
    source = root / "current/systemd/user"
    for name in MANAGED:
        if not (source / name).is_file():
            raise ValueError(f"release lacks {name}")
    changes = {name: source / name for name in MANAGED}
    # These three links are from the pre-release installer. Refuse to remove
    # independently managed overrides with the same filename.
    for service in SERVICES:
        name = f"{service}.d/90-local-inference.conf"
        path = unit_dir / name
        if path.is_symlink() and path.readlink().as_posix().endswith(f"/systemd/user/{name}"):
            changes[name] = None
        elif path.exists() or path.is_symlink():
            raise ValueError(f"unrecognized override: {path}")
    changes = {k: v for k, v in changes.items() if v is None or
               not ((unit_dir / k).is_symlink() and (unit_dir / k).readlink() == v)}
    if not changes:
        return
    backups = root / "unit-backups"
    backups.mkdir(mode=0o700, exist_ok=True)
    backup = Path(tempfile.mkdtemp(dir=backups))
    records = {}
    for name in changes:
        path = unit_dir / name
        if path.is_symlink():
            records[name] = {"symlink": str(path.readlink())}
        elif path.is_file():
            records[name] = "file"
            (backup / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup / name)
        elif path.exists():
            raise ValueError(f"unexpected unit path: {path}")
        else:
            records[name] = "missing"
    (backup / "units.json").write_text(json.dumps(records))
    print(f"Previous unit definitions: {backup}", flush=True)
    try:
        for name, target in changes.items():
            path = unit_dir / name
            if target is None:
                path.unlink()
            else:
                atomic_link(path, target)
    except BaseException:
        restore(backup, unit_dir)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--unit-dir", type=Path, default=UNITS)
    sub = parser.add_subparsers(dest="action", required=True)
    command = sub.add_parser("stage")
    command.add_argument("revision", nargs="?", default="HEAD")
    command.add_argument("--repo", type=Path, default=REPO)
    sub.add_parser("select").add_argument("revision")
    sub.add_parser("install-units")
    freeze = sub.add_parser("freeze-legacy")
    freeze.add_argument("backup", type=Path)
    freeze.add_argument("--checkout", type=Path, required=True)
    sub.add_parser("restore-units").add_argument("backup", type=Path)
    args = parser.parse_args()
    root = args.root.absolute()
    with locked(root):
        if args.action == "stage":
            print(stage(root, args.repo, args.revision))
        elif args.action == "freeze-legacy":
            print(freeze_legacy(root, args.backup, args.checkout))
        elif args.action == "select":
            select(root, args.revision)
        elif args.action == "install-units":
            install(root, args.unit_dir)
        else:
            restore(args.backup, args.unit_dir)


if __name__ == "__main__":
    main()
