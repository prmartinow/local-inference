"""Content-based identities for the local sentence-transformer serving path."""
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()


def read_config(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def model_files(directory):
    # Include active PyTorch artifacts, tokenizer, processors, pooling modules and
    # custom modeling code. Other backends and HF download bookkeeping are not
    # inputs to the PyTorch encoder. Traverse only declared ST module subtrees.
    modules = read_config(directory / "modules.json") or []
    directories = {directory}
    for module in modules:
        if module.get("path"):
            sub = directory / module["path"]
            if sub.is_dir():
                directories.add(sub)
    suffixes = {".json", ".txt", ".model", ".py", ".jinja", ".safetensors", ".bin", ".pt", ".vocab", ".tiktoken"}
    files = []
    for sub in sorted(directories):
        files.extend(p for p in sub.iterdir() if p.is_file() and p.suffix in suffixes)
    return sorted(files)


def artifact_info(path):
    """Snapshot the bytes once during model loading, outside registry/health locks."""
    path = path.resolve()
    if path.is_file():
        files = [path]
        # GGUF opens the other shards based on the first shard's filename.
        if "-00001-of-" in path.name:
            stem, count = path.name.rsplit("-00001-of-", 1)
            files = sorted(path.parent.glob(stem + "-?????-of-" + count))
        root = path.parent
    else:
        root = path
        files = model_files(root)
    manifest = {}
    for item in files:
        with item.open("rb") as handle:
            manifest[item.relative_to(root).as_posix()] = hashlib.file_digest(handle, "sha256").hexdigest()
    tokenizer = {name: sha for name, sha in manifest.items()
                 if any(key in Path(name).name for key in ("token", "vocab", "merges", "sentencepiece", "spiece"))}
    return {
        "path": str(path),
        "revision": digest(manifest) if manifest else None,
        "tokenizer": digest(tokenizer) if tokenizer else None,
        "pooling": read_config(root / "1_Pooling" / "config.json") if path.is_dir() else None,
    }


def encoder_settings(model):
    packages = {}
    for package in ("sentence-transformers", "transformers", "torch", "tokenizers"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    return {
        "runtime": packages,
        "weight_dtype": "bfloat16",
        "max_sequence_length": getattr(model, "max_seq_length", None),
        "padding_side": "left",
        "prompt_policy": {
            "default": getattr(model, "default_prompt_name", None),
            "prompts": dict(getattr(model, "prompts", {}) or {}),
        },
    }


def embedding_contract(artifact, dimensions, normalize, prompt, prompt_name):
    if not artifact or not artifact.get("revision") or not dimensions:
        return None
    # Repository names and machine paths can vary across aliases/hosts. Hash
    # the actual loaded content and encoding settings independently of either.
    unsigned = {k: v for k, v in artifact.items() if k not in {"path", "model"}}
    unsigned.update(schema_version=1, dimensions=dimensions, normalize=normalize)
    policy = unsigned["prompt_policy"]
    name = prompt_name if prompt_name is not None else policy["default"]
    effective = prompt if prompt is not None else policy["prompts"].get(name, "")
    # Query and document prompts may intentionally differ. Persist this role's
    # hash separately, so a client can pin both roles to the same vector space.
    return {**unsigned, "model": artifact["model"], "id": digest(unsigned),
            "input_prompt_hash": digest(effective)}
