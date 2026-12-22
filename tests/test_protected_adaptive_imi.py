import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools import protect


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_isolated_repo(tmp_path: Path, method: str = "adaptive_imi") -> tuple[Path, Path]:
    scope = protect.SCOPES[method]
    for rel in scope.exact_files:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# {rel}\n", encoding="utf-8")
    for rel_dir in scope.directories:
        sample = tmp_path / rel_dir / "sample.py"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text(f"# {rel_dir}\n", encoding="utf-8")
    lock_path = tmp_path / scope.lock_relpath
    assert protect.update(owner=True, method=method, root=tmp_path, lock_path=lock_path) == 0
    return tmp_path, lock_path


def test_adaptive_imi_protected_lock_is_current():
    result = subprocess.run(
        [sys.executable, "-m", "tools.protect", "check", "--method", "adaptive_imi"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "AdaptiveIMI protected code OK" in result.stdout


def test_shared_core_lock_is_valid():
    result = subprocess.run(
        [sys.executable, "-m", "tools.protect", "check", "--method", "shared_core"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Shared core code" in result.stdout


def test_detects_modified_protected_file(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    target = root / "adaptive_imi/attention/adaptive_imi.py"
    target.write_text("# tampered\n", encoding="utf-8")
    structural, drift, _ = protect.verify("adaptive_imi", root=root, lock_path=lock_path)
    assert not structural
    assert any("changed: adaptive_imi/attention/adaptive_imi.py" in item for item in drift)
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1


def test_detects_missing_protected_file(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    (root / "adaptive_imi/cache/decode.py").unlink()
    structural, drift, _ = protect.verify("adaptive_imi", root=root, lock_path=lock_path)
    assert not structural
    assert any("missing: adaptive_imi/cache/decode.py" in item for item in drift)
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1


def test_detects_unlisted_new_file_in_protected_dir(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    extra = root / "adaptive_imi/index/unlisted_extra.py"
    extra.write_text("# unlisted\n", encoding="utf-8")
    structural, drift, _ = protect.verify("adaptive_imi", root=root, lock_path=lock_path)
    assert not structural
    assert any("unlisted protected file: adaptive_imi/index/unlisted_extra.py" in item for item in drift)
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1


def test_detects_deleted_entry_from_lock_json(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    del data["files"]["adaptive_imi/attention/adaptive_imi.py"]
    data["aggregate_sha256"] = protect._aggregate_digest(data["files"])
    lock_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    structural, drift, _ = protect.verify("adaptive_imi", root=root, lock_path=lock_path)
    assert not structural
    assert any("unlisted protected file: adaptive_imi/attention/adaptive_imi.py" in item for item in drift)
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1


def test_detects_malformed_lock_json(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    lock_path.write_text("{not valid json", encoding="utf-8")
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1

    lock_path.write_text(json.dumps({"method": "wrong", "version": 1, "files": {}, "aggregate_sha256": "0" * 64}), encoding="utf-8")
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1


def test_detects_path_traversal_and_aggregate_mismatch(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    data["aggregate_sha256"] = "0" * 64
    lock_path.write_text(json.dumps(data), encoding="utf-8")
    structural, _, _ = protect.verify("adaptive_imi", root=root, lock_path=lock_path)
    assert any("aggregate_sha256" in item for item in structural)
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1

    data = json.loads(lock_path.read_text(encoding="utf-8"))
    data["files"]["../escape.py"] = "a" * 64
    data["aggregate_sha256"] = protect._aggregate_digest(data["files"])
    lock_path.write_text(json.dumps(data), encoding="utf-8")
    structural, _, _ = protect.verify("adaptive_imi", root=root, lock_path=lock_path)
    assert any("invalid path" in item for item in structural)
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 1


def test_ignores_pycache_and_pyc_in_protected_dirs(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    cache_file = root / "adaptive_imi/index/__pycache__/sample.cpython-310.pyc"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(b"bytecode")
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 0


def test_update_requires_owner_flag(tmp_path: Path):
    with pytest.raises(SystemExit):
        protect.update(owner=False, method="adaptive_imi", root=tmp_path)


def test_update_refuses_silently_dropping_deleted_protected_dir_file(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path)
    (root / "adaptive_imi/index/sample.py").unlink()
    with pytest.raises(SystemExit, match="previously locked files removed"):
        protect.update(owner=True, method="adaptive_imi", root=root, lock_path=lock_path)
    assert protect.update(
        owner=True,
        method="adaptive_imi",
        root=root,
        lock_path=lock_path,
        allow_removals=True,
    ) == 0
    assert protect.check("adaptive_imi", root=root, lock_path=lock_path) == 0

    lock_path.write_text("<<<<<<< HEAD\n{corrupt", encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot be parsed"):
        protect.update(owner=True, method="adaptive_imi", root=root, lock_path=lock_path)
    assert protect.update(
        owner=True,
        method="adaptive_imi",
        root=root,
        lock_path=lock_path,
        allow_removals=True,
    ) == 0


def test_shared_core_drift_warns_by_default_and_fails_strict(tmp_path: Path):
    root, lock_path = _make_isolated_repo(tmp_path, method="shared_core")
    (root / "adaptive_imi/engine/sample.py").write_text("# modified shared core\n", encoding="utf-8")
    assert protect.check("shared_core", root=root, lock_path=lock_path) == 0
    assert protect.check("shared_core", root=root, lock_path=lock_path, strict=True) == 1
