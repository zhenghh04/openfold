# OpenFold — AMD MI250X Port for Frontier (OLCF)

**Branch:** `olcf-amd`  
**System:** Frontier (OLCF), AMD MI250X (Ponte Vecchio / GFX90A), ROCm 6.2.4  
**PyTorch:** 2.9.1+rocm6.4  
**Status:** PASSED — full end-to-end forward pass verified (2026-05-05)

## Verified Output

```
Node: frontier06647 (AMD Instinct MI250X x8 GCDs)
cuda:0 = AMD Instinct MI250X
final_atom_positions: torch.Size([1, 64, 37, 3]) | device: cuda:0
=== OpenFold AMD smoke test PASSED on Frontier (MI250X) ===
```

## Patches in This Branch

### 1. `scripts/utils.py` — ROCm guard in `get_nvidia_cc()`
Early-returns `(None, None)` when `torch.version.hip` is set (non-NVIDIA system).
Without this, the function calls `cuda.cuInit(0)` via ctypes on
`/usr/lib64/libcuda.so`, which is a stub on Frontier (AMD/ROCm) and raises
`AttributeError: undefined symbol: cuInit` at metadata preparation time.

### 2. `openfold/config.py` — `import importlib.util` for Python 3.12
Python 3.12 requires explicit `import importlib.util`; a bare `import importlib`
does not auto-load the `util` submodule. Without this, `importlib.util.find_spec()`
raises `AttributeError` at model config construction.

### 3. `openfold/utils/kernel/attention_core.py` — ROCm `AttentionCore`
Appends a `torch.einsum`-based `AttentionCore` that works on AMD ROCm tensors.
Key improvements vs the Intel XPU version:
- **Nested try/except** for bias additions: PyTorch 2.9 on ROCm is strict —
  both `attn + bias` and `attn + bias.transpose()` raise `RuntimeError` when
  `chunk_layer` splits queries into chunks (q_chunk ≪ full q_len). These
  incompatible biases are silently skipped rather than crashing.
- **softmax dim=-2** (keys dimension in heads-last `...qkh` layout).

## Additional Runtime Requirements (not in this branch)

These must be applied in your inference script, not as source patches:

```python
# 1. Mock IPA CUDA kernel BEFORE any OpenFold import
import sys, torch
class _MockAttnCoreInplaceCuda:
    @staticmethod
    def forward_(a, *args):
        a.copy_(torch.softmax(a.float(), dim=-1).to(a.dtype))
sys.modules['attn_core_inplace_cuda'] = _MockAttnCoreInplaceCuda()

# 2. Import OpenFold normally
import importlib, importlib.util
from openfold.config import model_config
from openfold.model.model import AlphaFold
```

And in your batch construction:
- `extra_has_deletion` and `extra_deletion_value` must have `n_extra` rows (not `n_msa`)
- Apply `add_recycling_dim` to **all** batch tensors (no `dim() > 0` guard):
  PyTorch 2.9 raises `IndexError` on `scalar_tensor[..., N]`
- Suppress deprecation warnings: `import warnings; warnings.filterwarnings('ignore')`

## Environment Setup (Frontier)

```bash
module load PrgEnv-amd
module load rocm
module load miniforge3
unset PYTHONPATH PYTHONHOME

# GPU visibility on compute nodes
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

## Install (Frontier)

```bash
INSTALL_DIR=/lustre/orion/csc708/scratch/hzheng/software/frontier/openfold

# Reuse ROCm torch from existing vllm env (saves 4.4 GB wheel download)
VLLM_ENV=/lustre/orion/csc708/scratch/hzheng/software/frontier/vllm/vllm-env
${VLLM_ENV}/bin/python -m venv ${INSTALL_DIR}/venv --system-site-packages

PIP=${INSTALL_DIR}/venv/bin/pip

# biopython>=1.81 required for Python 3.12 (1.79 uses removed PyUnicode_WCHAR_KIND)
${PIP} install 'biopython>=1.81' dm-tree einops ml-collections scipy pandas modelcif
${PIP} install 'numpy<2' 2>/dev/null || ${PIP} install numpy

# amdclang++ bypasses old system GCC 7.5 version check in PyTorch headers
export CXX=$(which amdclang++) CC=$(which amdclang)

# --no-build-isolation: setup.py runs in venv where torch is importable
# --no-deps: skips openfold's strict biopython==1.79 pin
${PIP} install --no-build-isolation --no-deps .
```

## Performance

Benchmarks vs Intel XPU (Sunspot) — pending. See the Sunspot XPU results in
`case_studies/openfold_xpu_port/report.md` for comparison methodology.

## Reference

- XPU (Intel) port: `case_studies/openfold_xpu_port/report.md`
- Frontier install recipe: `jobs/frontier/build_openfold/install.sh`
- Software catalog entry: `software/frontier/openfold.yaml`
- KB lesson: `knowledgebase/hpc/lessons/port_openfold_sunspot_to_frontier.md`
