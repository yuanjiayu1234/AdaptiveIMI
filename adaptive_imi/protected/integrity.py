"""Runtime file-integrity and anti-monkeypatch guards for AdaptiveIMI.

This module complements static content locks (``tools/protect.py``) and AST
boundary tests (``tests/test_method_boundaries.py``). Check timing note:
runtime method checks run at trusted request/cache entry points and catch
class, subclass/mixin, descriptor, ``__code__``, deletion, and instance
overrides before execution begins; they do not claim to defend against
arbitrary adversarial same-process Python code mutating state mid-request.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable
import warnings


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = Path(__file__).resolve().parent / "adaptive_imi.lock.json"
ALLOW_MODIFIED_ENV = "ADAPTIVE_IMI_ALLOW_MODIFIED"


@dataclass(frozen=True)
class IntegrityReport:
    ok: bool
    modified: bool
    failures: tuple[str, ...] = ()
    checked_files: int = 0


@dataclass(frozen=True)
class _SealedMember:
    descriptor: Any
    codes: tuple[Any, ...]


_INTEGRITY_CACHE: dict[tuple[str, str, bool], IntegrityReport] = {}
_SEALED_CLASSES: dict[type, dict[str, _SealedMember]] = {}


def reset_integrity_cache() -> None:
    """Clear the process-level file integrity cache (intended for tests)."""
    _INTEGRITY_CACHE.clear()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _aggregate_sha256(files: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _is_hex_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def verify_protected_integrity(
    *,
    force: bool = False,
    root: Path | None = None,
    lock_path: Path | None = None,
) -> IntegrityReport:
    """Verify AdaptiveIMI protected source files against ``adaptive_imi.lock.json``.

    Results are cached per ``(root, lock_path, ADAPTIVE_IMI_ALLOW_MODIFIED)`` so
    repeated backend construction does not re-hash files on disk.
    """
    resolved_root = (root if root is not None else PACKAGE_ROOT).resolve()
    resolved_lock = (lock_path if lock_path is not None else DEFAULT_LOCK_PATH).resolve()
    allow_modified = os.environ.get(ALLOW_MODIFIED_ENV) == "1"
    cache_key = (str(resolved_root), str(resolved_lock), allow_modified)
    if not force and cache_key in _INTEGRITY_CACHE:
        report = _INTEGRITY_CACHE[cache_key]
        if not report.ok and not allow_modified:
            raise RuntimeError(
                "AdaptiveIMI protected source integrity check failed:\n"
                + "\n".join(f"- {item}" for item in report.failures)
            )
        return report

    failures: list[str] = []
    checked = 0
    lock: Any = None
    loaded = False
    try:
        lock = json.loads(resolved_lock.read_text(encoding="utf-8"))
        loaded = True
    except FileNotFoundError:
        failures.append(f"protected lock is missing: {resolved_lock}")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        failures.append(f"protected lock is unreadable/malformed: {exc}")

    if loaded and isinstance(lock, dict):
        files = lock.get("files")
        aggregate = lock.get("aggregate_sha256")
        if lock.get("method") != "adaptive_imi" or type(lock.get("version")) is not int or lock.get("version") != 1:
            failures.append("protected lock header is invalid")
        elif not isinstance(files, dict) or not _is_hex_sha256(aggregate):
            failures.append("protected lock schema is invalid")
        else:
            if _aggregate_sha256(files) != aggregate:
                failures.append("protected lock aggregate_sha256 mismatch")
            # In an installed wheel, only adaptive_imi/** is guaranteed beside the package.
            has_source_checkout = (resolved_root / "examples").is_dir() and (resolved_root / "tools").is_dir()
            for rel_name, expected in sorted(files.items()):
                if not isinstance(rel_name, str) or not _is_hex_sha256(expected):
                    failures.append(f"malformed lock entry: {rel_name!r}")
                    continue
                if not has_source_checkout and not rel_name.startswith("adaptive_imi/"):
                    continue
                rel = Path(rel_name)
                if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
                    failures.append(f"invalid lock entry path: {rel_name!r}")
                    continue
                target = (resolved_root / rel).resolve()
                try:
                    target.relative_to(resolved_root)
                except ValueError:
                    failures.append(f"lock entry escapes root: {rel_name!r}")
                    continue
                checked += 1
                if not target.is_file():
                    failures.append(f"missing: {rel_name}")
                elif _sha256_file(target) != expected:
                    failures.append(f"changed: {rel_name}")
    elif loaded:
        failures.append("protected lock top-level JSON must be an object")

    if failures:
        report = IntegrityReport(
            ok=False,
            modified=True,
            failures=tuple(failures),
            checked_files=checked,
        )
        _INTEGRITY_CACHE[cache_key] = report
        detail = "\n".join(f"- {item}" for item in failures)
        if allow_modified:
            warnings.warn(
                f"AdaptiveIMI protected code modified ({ALLOW_MODIFIED_ENV}=1 set); "
                f"marking backend modified=True:\n{detail}",
                RuntimeWarning,
                stacklevel=2,
            )
            return report
        raise RuntimeError(
            "AdaptiveIMI protected source integrity check failed "
            f"(set {ALLOW_MODIFIED_ENV}=1 to run with modified=True warning):\n{detail}"
        )

    report = IntegrityReport(ok=True, modified=False, failures=(), checked_files=checked)
    _INTEGRITY_CACHE[cache_key] = report
    return report


def _extract_codes(descriptor: Any) -> tuple[Any, ...]:
    if isinstance(descriptor, (staticmethod, classmethod)):
        func = descriptor.__func__
        return (getattr(func, "__code__", None),)
    if isinstance(descriptor, property):
        return (
            getattr(descriptor.fget, "__code__", None),
            getattr(descriptor.fset, "__code__", None),
            getattr(descriptor.fdel, "__code__", None),
        )
    return (getattr(descriptor, "__code__", None),)


def seal_protected_class(cls: type, method_names: Iterable[str]) -> None:
    """Record original descriptors and ``__code__`` objects for ``cls`` at import time."""
    sealed: dict[str, _SealedMember] = {}
    for name in method_names:
        if name not in cls.__dict__:
            raise KeyError(f"{cls.__name__} does not define protected member {name!r}")
        descriptor = cls.__dict__[name]
        sealed[name] = _SealedMember(descriptor=descriptor, codes=_extract_codes(descriptor))
    _SEALED_CLASSES[cls] = sealed


def reject_protected_overrides(base_cls: type, sub_cls: type, method_names: Iterable[str]) -> None:
    """Prevent subclasses (including multi-level subclasses and mixins) from overriding sealed methods."""
    protected = set(method_names)
    for mro_cls in sub_cls.__mro__:
        if mro_cls is base_cls:
            break
        for name in protected:
            if name in mro_cls.__dict__:
                raise TypeError(
                    f"{sub_cls.__name__} cannot override protected {base_cls.__name__}.{name} "
                    f"(defined on {mro_cls.__name__}); use composition instead"
                )


def verify_runtime_methods(target: Any) -> None:
    """Verify sealed class methods and instance attributes have not been monkeypatched."""
    cls = target if isinstance(target, type) else type(target)
    inst_dict = None if isinstance(target, type) else getattr(target, "__dict__", None)
    for base_cls in cls.__mro__:
        sealed = _SEALED_CLASSES.get(base_cls)
        if not sealed:
            continue
        for name, expected in sealed.items():
            if name not in base_cls.__dict__:
                raise RuntimeError(
                    f"AdaptiveIMI runtime integrity violation: {base_cls.__name__}.{name} was deleted"
                )
            current = base_cls.__dict__[name]
            if current is not expected.descriptor:
                raise RuntimeError(
                    f"AdaptiveIMI runtime integrity violation: {base_cls.__name__}.{name} was replaced"
                )
            if _extract_codes(current) != expected.codes:
                raise RuntimeError(
                    f"AdaptiveIMI runtime integrity violation: {base_cls.__name__}.{name}.__code__ was modified"
                )
            for mro_cls in cls.__mro__:
                if mro_cls is base_cls:
                    break
                if name in mro_cls.__dict__:
                    raise RuntimeError(
                        f"AdaptiveIMI runtime integrity violation: {mro_cls.__name__}.{name} overrides "
                        f"protected {base_cls.__name__}.{name}"
                    )
            if inst_dict is not None and name in inst_dict:
                raise RuntimeError(
                    f"AdaptiveIMI runtime integrity violation: instance attribute {name!r} shadows "
                    f"protected {base_cls.__name__}.{name}"
                )
