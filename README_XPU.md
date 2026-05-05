# OpenFold on Intel XPU (Ponte Vecchio / PVC)

This branch (`alcf-xpu`) adds compatibility for Intel Data Center GPU Max 1550
(Ponte Vecchio) on ALCF Aurora and Sunspot systems.

## Verified on

- **Sunspot** (ALCF): 128-node Intel PVC testbed
- `torch 2.10.0a0` (XPU build from Intel frameworks module)
- `intel_extension_for_pytorch 2.10.10`
- `openfold 2.2.0`

## Quick start

```bash
# On Sunspot/Aurora
module use /soft/modulefiles
module load frameworks   # provides torch + IPEX for XPU

python -m venv venv --system-site-packages
source venv/bin/activate
pip install -e . --no-build-isolation  # CppExtension fallback (no CUDA needed)
```

## Usage

Always call `enable_xpu_compat()` before importing openfold:

```python
from openfold.utils.xpu_compat import enable_xpu_compat
enable_xpu_compat()

# Then use openfold normally
from openfold.config import model_config
from openfold.model.model import AlphaFold

cfg = model_config('model_1', train=False, low_prec=True)
model = AlphaFold(cfg).to('xpu:0').eval()
```

## What was changed

| File | Change |
|---|---|
| `openfold/utils/kernel/attention_core.py` | Added XPU-compatible `AttentionCoreXPU` using `torch.einsum` |
| `openfold/utils/xpu_compat.py` | New: `enable_xpu_compat()`, `get_xpu_device()`, IPA kernel mock |
| `scripts/run_openfold_xpu.py` | New: Example XPU inference script |
| `README_XPU.md` | This file |

## Technical notes

- The custom CUDA softmax kernel (`attn_core_inplace_cuda`) is intercepted via
  `sys.modules` injection before any OpenFold import
- OpenFold's attention bias layout is `(..., q_seq, k_seq, heads)` — heads last
- All batch tensors require a trailing recycling dimension for the recycling loop
- Use `AlphaFold(cfg)` (full config), not `AlphaFold(cfg.model)`

See `case_studies/openfold_xpu_port/` for the full porting report.
