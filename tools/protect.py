"""Verify immutable AdaptiveIMI and shared-core source boundaries.

The lock is intentionally explicit: adding a file to the protected area is a
reviewed operation, rather than an accidental expansion of the boundary.
``--i-am-owner`` is only a confirmation switch; actual owner authorization is
enforced by repository permissions, CODEOWNERS, and branch protection.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
PROTECTED_DIR = ROOT / "adaptive_imi" / "protected"
LOCK = PROTECTED_DIR / "adaptive_imi.lock.json"
PROTECTED_DIRS = (
    ROOT / "adaptive_imi" / "index",
    ROOT / "adaptive_imi" / "kernels" / "csrc",
    ROOT / "examples" / "partition_tools",
)

IGNORED_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache"})
IGNORED_FILE_NAMES = frozenset({".DS_Store"})
IGNORED_SUFFIXES = frozenset({".pyc", ".pyo"})


@dataclass(frozen=True)
class LockScope:
    method: str
    lock_relpath: str
    exact_files: tuple[str, ...]
    directories: tuple[str, ...]
    strict_default: bool = True
    label: str = ""


SCOPES: dict[str, LockScope] = {
    "adaptive_imi": LockScope(
        method="adaptive_imi",
        lock_relpath="adaptive_imi/protected/adaptive_imi.lock.json",
        exact_files=(
            "adaptive_imi/attention/adaptive_imi.py",
            "adaptive_imi/cache/adaptive_imi.py",
            "adaptive_imi/cache/batch_promotion.py",
            "adaptive_imi/cache/capacity.py",
            "adaptive_imi/cache/decode.py",
            "adaptive_imi/cache/generated_maintenance.py",
            "adaptive_imi/cache/prefill_pipeline.py",
            "adaptive_imi/config/adaptive_imi.py",
            "adaptive_imi/kernels/native_adaptive_imi_ops.py",
            "tools/eval_suite/kmeans.py",
        ),
        directories=(
            "adaptive_imi/index",
            "adaptive_imi/kernels/csrc",
            "examples/partition_tools",
        ),
        strict_default=True,
        label="AdaptiveIMI protected code",
    ),
    "shared_core": LockScope(
        method="shared_core",
        lock_relpath="adaptive_imi/protected/shared_core.lock.json",
        exact_files=(
            "adaptive_imi/attention/base.py",
            "adaptive_imi/attention/full.py",
            "adaptive_imi/attention/ops.py",
            "adaptive_imi/attention/registry.py",
            "adaptive_imi/cache/base.py",
            "adaptive_imi/cache/full.py",
            "adaptive_imi/config/model.py",
            "adaptive_imi/config/request.py",
            "adaptive_imi/kernels/attention_ops.py",
            "adaptive_imi/kernels/attention_registry.py",
            "adaptive_imi/kernels/bundle.py",
            "adaptive_imi/kernels/capabilities.py",
            "adaptive_imi/kernels/contracts.py",
            "adaptive_imi/kernels/model_ops.py",
            "adaptive_imi/kernels/native.py",
            "adaptive_imi/kernels/provider.py",
            "adaptive_imi/kernels/sampling_ops.py",
        ),
        directories=(
            "adaptive_imi/api",
            "adaptive_imi/engine",
            "adaptive_imi/models",
        ),
        strict_default=False,
        label="Shared core code",
    ),
}


def _get_scope(method: str) -> LockScope:
    try:
        return SCOPES[method]
    except KeyError as exc:
        supported = ", ".join(sorted(SCOPES))
        raise ValueError(f"unsupported lock method {method!r}; expected one of: {supported}") from exc


def _is_ignored(path: Path) -> bool:
    if path.name in IGNORED_FILE_NAMES or path.suffix in IGNORED_SUFFIXES:
        return True
    return any(part in IGNORED_DIR_NAMES for part in path.parts)


def _is_hex_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _aggregate_digest(entries: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _resolve_entry_path(root: Path, name: str) -> Path | None:
    if not isinstance(name, str) or not name or "\\" in name or name.startswith("/"):
        return None
    rel = Path(name)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        return None
    root_resolved = root.resolve()
    candidate = (root_resolved / rel).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        return None
    return candidate


def _collect_scope_files(scope: LockScope, root: Path) -> list[str]:
    found: set[str] = set(scope.exact_files)
    for rel_dir in scope.directories:
        directory = root / rel_dir
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and not _is_ignored(path):
                found.add(path.relative_to(root).as_posix())
    return sorted(found)


def _payload(files: Iterable[str], *, method: str = "adaptive_imi", root: Path = ROOT) -> dict:
    entries = {name: _digest(root / name) for name in sorted(files)}
    return {
        "method": method,
        "version": 1,
        "files": entries,
        "aggregate_sha256": _aggregate_digest(entries),
    }


def _load(lock_path: Path) -> tuple[dict | None, list[str]]:
    try:
        raw = lock_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, [f"lock file is missing: {lock_path}"]
    except OSError as exc:
        return None, [f"unable to read lock file {lock_path}: {exc}"]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, [f"malformed lock JSON ({lock_path}): {exc}"]
    if not isinstance(data, dict):
        return None, [f"malformed lock JSON ({lock_path}): top-level value must be an object"]
    return data, []


def _validate_lock_schema(lock: dict, expected_method: str) -> list[str]:
    errors: list[str] = []
    if lock.get("method") != expected_method:
        errors.append(
            f"lock method mismatch: expected {expected_method!r}, got {lock.get('method')!r}"
        )
    version = lock.get("version")
    if type(version) is not int or version != 1:
        errors.append(f"unsupported lock version: {version!r}")
    files = lock.get("files")
    if not isinstance(files, dict):
        errors.append("malformed lock JSON: 'files' must be an object")
    else:
        for name, digest in files.items():
            if not isinstance(name, str) or not _is_hex_sha256(digest):
                errors.append(f"malformed lock entry: {name!r}")
    aggregate = lock.get("aggregate_sha256")
    if not _is_hex_sha256(aggregate):
        errors.append("malformed lock JSON: 'aggregate_sha256' must be a 64-char hex sha256")
    return errors


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def verify(
    method: str = "adaptive_imi",
    *,
    root: Path = ROOT,
    lock_path: Path | None = None,
) -> tuple[list[str], list[str], int]:
    """Verify a lock scope and return ``(structural_errors, drift_failures, file_count)``."""
    scope = _get_scope(method)
    target_lock = lock_path if lock_path is not None else (root / scope.lock_relpath)
    lock, load_errors = _load(target_lock)
    if load_errors or lock is None:
        return load_errors, [], 0

    structural_errors = _validate_lock_schema(lock, scope.method)
    if structural_errors:
        return structural_errors, [], 0

    files: dict[str, str] = lock["files"]
    if _aggregate_digest(files) != lock["aggregate_sha256"]:
        structural_errors.append("lock aggregate_sha256 does not match its file entries")

    drift_failures: list[str] = []
    listed = set(files)
    expected_scope = _collect_scope_files(scope, root)
    for name in expected_scope:
        if name not in listed:
            drift_failures.append(f"unlisted protected file: {name}")

    for name, expected in sorted(files.items()):
        resolved = _resolve_entry_path(root, name)
        if resolved is None:
            structural_errors.append(f"invalid path in lock: {name!r}")
            continue
        if not resolved.is_file():
            drift_failures.append(f"missing: {name}")
        elif _digest(resolved) != expected:
            drift_failures.append(f"changed: {name}")

    return structural_errors, drift_failures, len(files)


def check(
    method: str = "adaptive_imi",
    *,
    root: Path = ROOT,
    lock_path: Path | None = None,
    strict: bool | None = None,
) -> int:
    scope = _get_scope(method)
    enforce = scope.strict_default if strict is None else strict
    structural_errors, drift_failures, file_count = verify(
        method, root=root, lock_path=lock_path
    )
    if structural_errors:
        print(f"{scope.label} lock is invalid:")
        print("\n".join(f"- {item}" for item in structural_errors + drift_failures))
        return 1
    if drift_failures:
        if enforce:
            print(f"{scope.label} modified:")
            print("\n".join(f"- {item}" for item in drift_failures))
            return 1
        print(f"WARNING: {scope.label} modified (run AdaptiveIMI golden/regression checks):")
        print("\n".join(f"- {item}" for item in drift_failures))
        return 0
    print(f"{scope.label} OK ({file_count} files)")
    return 0


def update(
    *,
    owner: bool,
    method: str = "adaptive_imi",
    root: Path = ROOT,
    lock_path: Path | None = None,
    allow_removals: bool = False,
) -> int:
    if not owner:
        raise SystemExit("tools.protect update requires --i-am-owner")
    scope = _get_scope(method)
    target_lock = lock_path if lock_path is not None else (root / scope.lock_relpath)
    files = _collect_scope_files(scope, root)
    missing = [name for name in files if not (root / name).is_file()]
    if missing:
        raise SystemExit("protected files missing: " + ", ".join(missing))
    if target_lock.is_file() and not allow_removals:
        prev_lock, load_errors = _load(target_lock)
        if load_errors or not isinstance(prev_lock, dict) or not isinstance(prev_lock.get("files"), dict):
            detail = "; ".join(load_errors) if load_errors else "missing 'files' mapping"
            raise SystemExit(
                f"existing lock {target_lock} cannot be parsed ({detail}); "
                "fix it or pass --allow-removals to overwrite"
            )
        current = set(files)
        removed = sorted(name for name in prev_lock["files"] if name not in current)
        if removed:
            raise SystemExit(
                "previously locked files removed (pass --allow-removals to confirm): "
                + ", ".join(removed)
            )
    payload = _payload(files, method=scope.method, root=root)
    _write_atomic(target_lock, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"updated {target_lock} ({len(files)} files)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    check_parser = sub.add_parser("check")
    check_parser.add_argument(
        "--method",
        default="adaptive_imi",
        choices=sorted(SCOPES),
        help="Lock scope to verify (default: adaptive_imi).",
    )
    check_parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warning-only lock drift (e.g. shared_core) as a failure.",
    )

    update_parser = sub.add_parser("update")
    update_parser.add_argument(
        "--method",
        default="adaptive_imi",
        choices=sorted(SCOPES),
        help="Lock scope to update (default: adaptive_imi).",
    )
    update_parser.add_argument("--i-am-owner", action="store_true")
    update_parser.add_argument(
        "--allow-removals",
        action="store_true",
        help="Confirm intentional removal of previously locked files from the lock.",
    )

    args = parser.parse_args(argv)
    if args.command == "check":
        return check(
            args.method,
            strict=True if args.strict else None,
        )
    return update(
        owner=args.i_am_owner,
        method=args.method,
        allow_removals=args.allow_removals,
    )


if __name__ == "__main__":
    raise SystemExit(main())
