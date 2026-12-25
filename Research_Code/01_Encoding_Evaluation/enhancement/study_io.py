"""I/O and hash helpers for the separate enhancement study."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(path: Path, base: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if sha256(base / relative) != expected:
            raise SystemExit(f"manifest mismatch: {relative}")
    return sha256(path)


def write_manifest(directory: Path, name: str = "MANIFEST.sha256") -> Path:
    path = directory / name
    files = sorted(item for item in directory.rglob("*") if item.is_file() and item != path)
    path.write_text("".join(
        f"{sha256(item)}  {item.relative_to(directory)}\n" for item in files),
        encoding="utf-8")
    return path


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_run_bundle(directory: Path, run_id: str, row: dict, trace: list[dict]) -> None:
    """Durably commit one complete run and all of its checkpoints atomically."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{run_id}.json"
    temporary = directory / f"{run_id}.json.tmp"
    payload = json.dumps({"row": row, "trace": trace}, separators=(",", ":")) + "\n"
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)


def load_run_bundles(directory: Path, expected_trace_points: tuple[int, ...]) -> dict[str, dict]:
    bundles = {}
    if not directory.exists():
        return bundles
    for path in sorted(directory.glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        row, trace = value["row"], value["trace"]
        run_id = row["run_id"]
        if path.stem != run_id or run_id in bundles:
            raise SystemExit(f"invalid or duplicate committed bundle: {path}")
        if row.get("failure_status"):
            raise SystemExit(f"failed run present in completed bundles: {run_id}")
        points = tuple(item["proposals"] for item in trace)
        if points != expected_trace_points or any(item.get("run_id") != run_id for item in trace):
            raise SystemExit(f"checkpoint-incomplete committed bundle: {run_id}")
        bundles[run_id] = value
    return bundles


def materialize_jsonl(directory: Path, tasks: list[dict], run_path: Path,
                      trace_path: Path, expected_trace_points: tuple[int, ...]) -> None:
    bundles = load_run_bundles(directory, expected_trace_points)
    expected = [task["run_id"] for task in tasks]
    if set(bundles) != set(expected) or len(expected) != len(set(expected)):
        raise SystemExit("cannot materialize incomplete or duplicate run grid")
    run_tmp = run_path.with_suffix(run_path.suffix + ".tmp")
    trace_tmp = trace_path.with_suffix(trace_path.suffix + ".tmp")
    with run_tmp.open("w", encoding="utf-8") as runs, \
            trace_tmp.open("w", encoding="utf-8") as traces:
        for run_id in expected:
            bundle = bundles[run_id]
            runs.write(json.dumps(bundle["row"], separators=(",", ":")) + "\n")
            for item in bundle["trace"]:
                traces.write(json.dumps(item, separators=(",", ":")) + "\n")
        runs.flush(); traces.flush(); os.fsync(runs.fileno()); os.fsync(traces.fileno())
    os.replace(run_tmp, run_path)
    os.replace(trace_tmp, trace_path)
