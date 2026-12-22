"""AST-based static boundary checks for sparse attention method isolation.

Static AST checks catch accidental monkeypatching, attribute mutation,
forbidden cross-boundary imports (``adaptive_imi/methods/**`` <-> protected
AdaptiveIMI area), and new method-name branches in shared core.

Known limitations of static AST analysis:
- Dynamic imports (``importlib.import_module``) and dynamically computed
  attribute names are not statically decidable; runtime integrity and
  class/instance checks complement this suite.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

from tools.protect import SCOPES


REPO_ROOT = Path(__file__).resolve().parents[1]

PROTECTED_EXACT_FILES = frozenset(SCOPES["adaptive_imi"].exact_files)
PROTECTED_DIR_PREFIXES = tuple(f"{d.rstrip('/')}/" for d in SCOPES["adaptive_imi"].directories)

PROTECTED_MODULES = frozenset(
    {
        "adaptive_imi.attention.adaptive_imi",
        "adaptive_imi.cache.adaptive_imi",
        "adaptive_imi.cache.batch_promotion",
        "adaptive_imi.cache.capacity",
        "adaptive_imi.cache.decode",
        "adaptive_imi.cache.prefill_pipeline",
        "adaptive_imi.config.adaptive_imi",
        "adaptive_imi.kernels.native_adaptive_imi_ops",
    }
)
PROTECTED_MODULE_PREFIXES = ("adaptive_imi.index",)

PROTECTED_SYMBOLS: dict[str, str] = {
    "adaptive_imi.attention.adaptive_imi.AdaptiveIMIAttentionBackend": "AdaptiveIMIAttentionBackend",
    "adaptive_imi.attention.adaptive_imi.AdaptiveIMISession": "AdaptiveIMISession",
    "adaptive_imi.cache.adaptive_imi.AdaptiveIMIKVCache": "AdaptiveIMIKVCache",
    "adaptive_imi.config.adaptive_imi.AdaptiveIMIConfig": "AdaptiveIMIConfig",
    "adaptive_imi.AdaptiveIMIConfig": "AdaptiveIMIConfig",
}


def _is_protected_file(rel_posix: str) -> bool:
    return rel_posix in PROTECTED_EXACT_FILES or rel_posix.startswith(PROTECTED_DIR_PREFIXES)


def _is_methods_file(rel_posix: str) -> bool:
    return rel_posix.startswith("adaptive_imi/methods/")


def _is_protected_module(module_name: str) -> bool:
    if module_name in PROTECTED_MODULES:
        return True
    return any(
        module_name == prefix or module_name.startswith(prefix + ".")
        for prefix in PROTECTED_MODULE_PREFIXES
    )


def _is_methods_module(module_name: str) -> bool:
    return module_name == "adaptive_imi.methods" or module_name.startswith("adaptive_imi.methods.")


def _module_name_for_relpath(rel_posix: str) -> str:
    path = Path(rel_posix)
    parts = list(path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_from_import(current_module: str, is_package_init: bool, level: int, module: str | None) -> str:
    if level == 0:
        return module or ""
    parts = current_module.split(".") if current_module else []
    base = parts if is_package_init else parts[:-1]
    up = level - 1
    if up > len(base):
        return module or ""
    prefix = base[: len(base) - up] if up else base
    if module:
        return ".".join(prefix + module.split("."))
    return ".".join(prefix)


def _is_protected_target(fqn: str | None) -> bool:
    if not fqn:
        return False
    if fqn in PROTECTED_SYMBOLS or _is_protected_module(fqn):
        return True
    return any(fqn.startswith(symbol + ".") for symbol in PROTECTED_SYMBOLS)


def _resolve_expr_fqn(node: ast.AST, env: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Attribute):
        parent = _resolve_expr_fqn(node.value, env)
        if parent:
            return f"{parent}.{node.attr}"
    return None


def scan_source(source: str, rel_posix: str) -> list[str]:
    """Scan one Python source string at ``rel_posix`` and return boundary violations."""
    tree = ast.parse(source, filename=rel_posix)
    is_protected = _is_protected_file(rel_posix)
    is_methods = _is_methods_file(rel_posix)
    current_module = _module_name_for_relpath(rel_posix)
    is_pkg_init = rel_posix.endswith("/__init__.py") or rel_posix == "__init__.py"

    env: dict[str, str] = {}
    violations: list[str] = []

    def check_import(imported_module: str, lineno: int) -> None:
        if is_methods and _is_protected_module(imported_module):
            violations.append(
                f"{rel_posix}:{lineno}: methods/** must not import protected module {imported_module!r}"
            )
        if is_protected and _is_methods_module(imported_module):
            violations.append(
                f"{rel_posix}:{lineno}: protected area must not import methods module {imported_module!r}"
            )

    def check_target_mutation(target: ast.AST, lineno: int, action: str) -> None:
        if is_protected:
            return
        if isinstance(target, ast.Attribute):
            owner_fqn = _resolve_expr_fqn(target.value, env)
            if _is_protected_target(owner_fqn):
                violations.append(
                    f"{rel_posix}:{lineno}: {action} on protected target {owner_fqn}.{target.attr}"
                )
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                check_target_mutation(elt, lineno, action)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                check_import(alias.name, node.lineno)
                if alias.asname:
                    env[alias.asname] = alias.name
                else:
                    top = alias.name.split(".")[0]
                    env[top] = top
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_import(current_module, is_pkg_init, node.level, node.module)
            if base:
                check_import(base, node.lineno)
            for alias in node.names:
                if alias.name == "*":
                    continue
                fqn = f"{base}.{alias.name}" if base else alias.name
                check_import(fqn, node.lineno)
                env[alias.asname or alias.name] = fqn

    # Second pass: track simple local aliases (``x = ProtectedClass``) and inspect mutations.
    class _MutationVisitor(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign) -> None:
            rhs_fqn = _resolve_expr_fqn(node.value, env)
            for target in node.targets:
                check_target_mutation(target, node.lineno, "attribute assignment")
                if isinstance(target, ast.Name) and rhs_fqn:
                    env[target.id] = rhs_fqn
            self.generic_visit(node)

        def visit_AugAssign(self, node: ast.AugAssign) -> None:
            check_target_mutation(node.target, node.lineno, "augmented attribute assignment")
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            check_target_mutation(node.target, node.lineno, "annotated attribute assignment")
            if isinstance(node.target, ast.Name) and node.value is not None:
                rhs_fqn = _resolve_expr_fqn(node.value, env)
                if rhs_fqn:
                    env[node.target.id] = rhs_fqn
            self.generic_visit(node)

        def visit_Delete(self, node: ast.Delete) -> None:
            for target in node.targets:
                check_target_mutation(target, node.lineno, "attribute deletion")
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            if not is_protected and isinstance(node.func, ast.Name) and node.func.id in ("setattr", "delattr"):
                if node.args:
                    target_fqn = _resolve_expr_fqn(node.args[0], env)
                    if _is_protected_target(target_fqn):
                        violations.append(
                            f"{rel_posix}:{node.lineno}: {node.func.id}() on protected target {target_fqn}"
                        )
            self.generic_visit(node)

    _MutationVisitor().visit(tree)
    return violations


def scan_repository(root: Path = REPO_ROOT, dirs: Iterable[str] = ("adaptive_imi", "tools")) -> list[str]:
    violations: list[str] = []
    for rel_dir in dirs:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel_posix = path.relative_to(root).as_posix()
            violations.extend(scan_source(path.read_text(encoding="utf-8"), rel_posix))
    return violations


def test_repository_respects_method_boundaries():
    violations = scan_repository(REPO_ROOT)
    assert not violations, "Method boundary violations:\n" + "\n".join(violations)


def test_rejects_direct_and_aliased_monkeypatch():
    samples = [
        (
            "adaptive_imi/attention/other.py",
            "from .adaptive_imi import AdaptiveIMIAttentionBackend\n"
            "AdaptiveIMIAttentionBackend.decode_step = lambda *a, **k: None\n",
        ),
        (
            "adaptive_imi/methods/demo/patch.py",
            "from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend as B\n"
            "B.decode_step = lambda *a, **k: None\n",
        ),
        (
            "adaptive_imi/attention/other.py",
            "import adaptive_imi.attention.adaptive_imi as mod\n"
            "mod.AdaptiveIMIAttentionBackend.decode_step = None\n",
        ),
        (
            "adaptive_imi/attention/other.py",
            "from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend\n"
            "alias = AdaptiveIMIAttentionBackend\n"
            "alias.forward_decode = None\n",
        ),
        (
            "adaptive_imi/attention/other.py",
            "from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache\n"
            "setattr(AdaptiveIMIKVCache, 'prepare_decode', None)\n",
        ),
        (
            "adaptive_imi/attention/other.py",
            "from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache\n"
            "delattr(AdaptiveIMIKVCache, 'prepare_decode')\n",
        ),
        (
            "adaptive_imi/attention/other.py",
            "from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend\n"
            "del AdaptiveIMIAttentionBackend.decode_step\n",
        ),
    ]
    for rel_path, code in samples:
        violations = scan_source(code, rel_path)
        assert violations, f"expected violation for {rel_path}:\n{code}"


def test_rejects_cross_boundary_imports():
    bad_method_import = scan_source(
        "from adaptive_imi.index.partition import load_partition_spec\n",
        "adaptive_imi/methods/custom/backend.py",
    )
    assert bad_method_import

    bad_reverse_import = scan_source(
        "from adaptive_imi.methods.custom import CustomBackend\n",
        "adaptive_imi/attention/adaptive_imi.py",
    )
    assert bad_reverse_import


def test_allows_legitimate_registration_and_unrelated_classes():
    legitimate_registration = scan_source(
        "from adaptive_imi.attention.base import AttentionBackendCapabilities\n"
        "from adaptive_imi.attention.registry import register_backend\n"
        "class MyBackend:\n"
        "    capabilities = AttentionBackendCapabilities(graph_decode=False)\n"
        "    def decode_step(self): return None\n"
        "MyBackend.decode_step = lambda self: None\n"
        "register_backend('my_backend', MyBackend)\n",
        "adaptive_imi/methods/my_backend/backend.py",
    )
    assert not legitimate_registration
