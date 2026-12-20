"""Portable OpenLane checkpoint for CI: preserve state and its referenced views."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile

PREFIX = PurePosixPath("/workspace")
LIMIT = 174 * 1024 * 1024
MANIFEST = "manifest.json"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def safe_view(value, root):
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unexpected state view path: {value}")
    try:
        rel = path.relative_to(PREFIX)
    except ValueError as exc:
        raise ValueError(f"State view outside the mounted design: {value}") from exc
    if not rel.parts or rel.parts[0] not in ("runs", "checkpoint-probe"):
        raise ValueError(f"Unexpected state view directory: {value}")
    target = (root / str(rel)).resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"Missing or unsafe state view: {value}")
    return str(rel)

def referenced_views(state, root):
    def walk(value):
        if value is None:
            return
        if isinstance(value, str):
            yield safe_view(value, root)
        elif isinstance(value, dict):
            for member in value.values():
                yield from walk(member)
        elif isinstance(value, list):
            for member in value:
                yield from walk(member)
        else:
            raise ValueError(f"Unexpected view type: {type(value).__name__}")
    data = json.loads(state.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected a State object")
    # Metrics can contain arbitrary strings and numbers; they are not file views.
    views = set(walk({k: v for k, v in data.items() if k != "metrics"}))
    if not views:
        raise ValueError("State contains no design views")
    return views

def pack(root, state, config, archive, commit):
    state = state.resolve(strict=True)
    state_rel = state.relative_to(root).as_posix()
    files = referenced_views(state, root) | {state_rel}
    manifest = {"version": 1, "commit": commit, "config_sha256": digest(config),
                "state": state_rel, "views": sorted(files)}
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".tmp")
    import io
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=6, dereference=True) as tar:
            payload = json.dumps(manifest, indent=2).encode()
            info = tarfile.TarInfo(MANIFEST)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
            for name in sorted(files):
                tar.add(root / name, arcname=name, recursive=False)
        nbytes = temporary.stat().st_size
        if nbytes > LIMIT:
            raise ValueError(f"Checkpoint is {nbytes} bytes; exceeds {LIMIT} byte cap")
        temporary.replace(archive)
        print(f"Checkpoint: {nbytes} bytes; {len(files)} files")
    finally:
        temporary.unlink(missing_ok=True)

def restore(root, config, archive, commit):
    if archive.stat().st_size > LIMIT:
        raise ValueError("Checkpoint exceeds storage cap")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        by_name = {m.name: m for m in members}
        if len(members) != len(by_name) or MANIFEST not in by_name:
            raise ValueError("Invalid manifest or duplicate archive members")
        entry = by_name[MANIFEST]
        if not entry.isfile() or entry.size > 1024 * 1024:
            raise ValueError("Invalid manifest")
        manifest = json.load(tar.extractfile(entry))
        if manifest["version"] != 1 or manifest["commit"] != commit or manifest["config_sha256"] != digest(config):
            raise ValueError("Checkpoint is from a different commit or configuration")
        expected = set(manifest["views"])
        if set(by_name) != expected | {MANIFEST} or manifest["state"] not in expected:
            raise ValueError("Checkpoint manifest and contents differ")
        # Validate paths, types and total expanded size before restoring anything.
        if sum(m.size for m in members) > 8 * 1024**3:
            raise ValueError("Checkpoint expands beyond 8 GiB")
        for name in expected:
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] not in ("runs", "checkpoint-probe"):
                raise ValueError(f"Unsafe archive path: {name}")
            target = root / name
            if not by_name[name].isfile() or not target.resolve().is_relative_to(root) or target.exists():
                raise ValueError(f"Unsafe or existing checkpoint target: {name}")
        import shutil
        for name in sorted(expected):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(by_name[name]) as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest)
    state = root / manifest["state"]
    if referenced_views(state, root) | {manifest["state"]} != expected:
        raise ValueError("Restored state does not match the checkpoint")
    print("/workspace/" + manifest["state"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pack", "restore"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--state", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA"), required="GITHUB_SHA" not in os.environ)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.mode == "pack":
        if args.state is None:
            parser.error("pack requires --state")
        pack(root, args.state, args.config, args.archive, args.commit)
    else:
        restore(root, args.config, args.archive, args.commit)

if __name__ == "__main__":
    main()
