"""Validate the complete public evidence inventory."""
import hashlib
import json
from pathlib import Path


def verify_manifest(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    listed = [entry["file"] for entry in manifest["records"]]
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file() and (path.name.endswith(".json") or path.name.endswith(".json.gz"))} - {"manifest.json", "index.json"}
    if len(set(listed)) != len(listed) or set(listed) != actual:
        raise ValueError("Evidence inventory differs from the manifest")
    for entry in manifest["records"]:
        path = directory / entry["file"]
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Evidence path escapes result directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {entry['file']}")
    return manifest
