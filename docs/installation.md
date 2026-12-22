# Installation and first generation

[Overview](../README.md) · [Methods](methods.md) · [Evaluation](evaluation.md)

Use a Linux host with an NVIDIA GPU, a working NVIDIA driver, a CUDA toolkit including `nvcc`, and a C++17 compiler. The native provider requires FlashAttention and FlashInfer. There is no CPU attention fallback. Reserve disk space for compiled extensions and host RAM for pinned KV.

[Package metadata](../pyproject.toml) requires Python 3.10+ and PyTorch 2.5+. These are lower bounds. One working environment used Python 3.10.20, PyTorch 2.13.0+cu132, CUDA toolkit 13.2, flash-attn 2.7.3, flashinfer-python 0.7.5.post1 and Transformers 5.20.2 on an RTX 4090. This records an observed environment, not a compatibility matrix.

## 1. Build a source environment

```bash
git clone https://github.com/yuanjiayu1234/AdaptiveIMI.git
cd AdaptiveIMI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja psutil
nvidia-smi
nvcc --version
c++ --version
```

Install a CUDA-enabled PyTorch build compatible with your driver and toolkit first. The following commands use the default package index. If you need a different PyTorch index, adjust the first command. Use compatible prebuilt attention wheels when available.

```bash
python -m pip install 'torch>=2.5'
python -m pip install -e '.[models,benchmarks]' pytest
python -m pip install flashinfer-python
python -m pip install flash-attn --no-build-isolation
python -m pip check
```

The editable install exposes `adaptive_imi`. Run `tools` and `examples` from the repository root. For generation alone the `benchmarks` extra is optional.

## 2. Verify the runtime

```bash
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable to PyTorch"
import flashinfer
from flash_attn import flash_attn_func, flash_attn_with_kvcache
from adaptive_imi.attention.registry import registered_backends
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(registered_backends())
PY
python -m adaptive_imi.benchmarks --list-datasets --list-models
python -m pytest -q tests/test_public_backend_selection.py tests/test_method_boundaries.py
```

Expect both `adaptive_imi` and `full` in the registry. These checks do not load weights or exercise sparse CUDA kernels.

## 3. Generate with local files

Point `MODEL` to a local Hugging Face checkpoint directory containing the model configuration, tokenizer and weights. Use a supported dense checkpoint and a UTF-8 prompt that fits its context window including the requested output. For a sparse check use several thousand input tokens.

```bash
export MODEL=/absolute/path/to/model
export PROMPT=/absolute/path/to/prompt.txt
export CUDA_VISIBLE_DEVICES=0
```

Run the [Python example](../README.md#how-inference-works) in that shell. Check the printed token count and completion. The first sparse request can compile native extensions. Warm up each backend separately before timing.

## Troubleshooting

| Symptom | Check |
|---|---|
| CUDA unavailable | Verify GPU visibility and that `torch.version.cuda` is populated. |
| Missing compiler or extension build failure | Check `CUDA_HOME`, `nvcc`, Ninja, C++17 support and write access to the extension cache. Reduce `MAX_JOBS` for host memory pressure. |
| Undefined symbol importing flash-attn | Reinstall a wheel matching the active Python, PyTorch and CUDA ABI or rebuild in that environment. |
| Out of memory | Start with one request and a shorter input. Check both GPU and pinned host memory. Reduce prefill chunk size if temporary tensors dominate. |
| Learned partition fails validation | Use the partition for the exact model configuration or explicitly run the sequential baseline. |
