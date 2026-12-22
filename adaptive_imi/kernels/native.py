"""Builds and loads the library's own C++/CUDA extensions on first use."""
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import os
import re
import shlex
import subprocess

CSRC = Path(__file__).parent / "csrc"


@lru_cache(maxsize=8)
def check_toolkit(cuda_home, nvcc_override=None):
    """Check the selected nvcc against its headers before starting a build."""
    if not cuda_home:
        raise RuntimeError('CUDA_HOME is unset; activate the environment and select a CUDA toolkit')
    root = Path(cuda_home)
    compiler_command = shlex.split(nvcc_override) if nvcc_override else [str(root / 'bin/nvcc')]
    nvcc = ' '.join(compiler_command)
    candidates = [root / 'targets' / f'{platform.machine()}-linux/include/cuda.h',
                  root / 'include/cuda.h']
    header = next((p for p in candidates if p.is_file()), None)
    try:
        version = subprocess.run([*compiler_command, '--version'], check=True, capture_output=True,
                                 text=True, timeout=5).stdout
        compiler = re.search(r'release\s+(\d+)\.(\d+)', version)
        headers = re.search(r'^\s*#\s*define\s+CUDA_VERSION\s+(\d+)',
                            header.read_text() if header else '', re.MULTILINE)
        if compiler is None or headers is None:
            raise ValueError('cannot determine compiler/header versions')
        compiler_major = int(compiler[1])
        header_major = int(headers[1]) // 1000
        if compiler_major != header_major:
            raise ValueError(f'nvcc {compiler[1]}.{compiler[2]} != header CUDA_VERSION={headers[1]}')
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f'CUDA toolkit check failed: nvcc={nvcc}, header={header}: {exc}. '
                           'Activate your environment and set CUDA_HOME to a consistent toolkit.') from exc


def _toolkit_include_paths():
    from torch.utils.cpp_extension import CUDA_HOME

    # Conda CUDA toolkits keep runtime headers under targets rather than include.
    # Use only the selected toolkit so headers cannot come from another version.
    paths = []
    if CUDA_HOME:
        target = Path(CUDA_HOME) / "targets" / f"{platform.machine()}-linux" / "include"
        if (target / "cuda_runtime.h").is_file():
            paths.append(str(target))
        if (target / "cccl" / "thrust" / "complex.h").is_file():
            paths.append(str(target / "cccl"))
    return paths


def extension_name_for_sources(name, sources, *, include=(), csrc_root=CSRC):
    """Append an 8-char content hash of the extension's C++/CUDA sources and headers."""
    root = Path(csrc_root)
    files = set()
    for rel in sources:
        files.add(root / rel)
    for inc in include:
        inc_dir = root / inc
        if inc_dir.is_dir():
            for path in inc_dir.rglob("*"):
                if path.is_file() and path.suffix in {".h", ".hpp", ".cuh", ".cu", ".cpp"}:
                    files.add(path)
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"{name}_{digest.hexdigest()[:8]}"


def _load(name, sources, *, include=(), cflags=(), ldflags=()):
    from torch.utils.cpp_extension import load, CUDA_HOME

    check_toolkit(CUDA_HOME, os.environ.get('PYTORCH_NVCC'))
    versioned_name = extension_name_for_sources(name, sources, include=include)

    try:
        return load(
            name=versioned_name,
            sources=[str(CSRC / source) for source in sources],
            extra_cflags=["-O3", *cflags],
            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
            extra_ldflags=list(ldflags),
            extra_include_paths=[str(CSRC / path) for path in include] + _toolkit_include_paths(),
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Unable to build/load the AdaptiveIMI extension {versioned_name!r}; "
            "a CUDA toolkit matching PyTorch and a C++17 compiler are required"
        ) from exc


@lru_cache(maxsize=1)
def load_hard_budget():
    """Hard-budget cluster selection and device-side recent KV."""
    return _load("adaptiveimi_hard_budget_v1", ["hard_budget.cu"])


@lru_cache(maxsize=1)
def load_batch_promotion():
    """Batch hot/cold page-cache maintenance."""
    return _load("adaptiveimi_batch_promotion_v1", ["batch_promotion.cu"])


@lru_cache(maxsize=1)
def load_retrieval():
    """Query-to-centroid similarity and generated-token routing."""
    return _load("adaptiveimi_retrieval_v1",
                 ["retrieval/gpu_bindings.cpp", "retrieval/compute_wrappers.cpp",
                  "retrieval/generated_page_packer.cpp", "retrieval/compute_impl.cu"])


@lru_cache(maxsize=1)
def load_gather():
    """Cache-aware retrieval plan and KV gather into the execution buffer."""
    return _load("adaptiveimi_gather_v2", ["gather/gather_copy.cu"], include=["gather"])


@lru_cache(maxsize=1)
def load_index_builder():
    """Eight-way subspace k-means index build and CPU KV reorder."""
    return _load("adaptiveimi_index_builder_v1",
                 ["index_builder/hybrid_8way_bindings.cpp", "index_builder/reorder_core.cpp",
                  "index_builder/hybrid_8way_builder.cu"],
                 include=["index_builder"], cflags=["-fopenmp", "-march=native"], ldflags=["-fopenmp"])
