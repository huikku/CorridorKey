# CorridorKey — Codebase Assessment

**Date:** March 2, 2026  
**Repository:** [github.com/huikku/CorridorKey](https://github.com/huikku/CorridorKey) (forked from nikopueringer/CorridorKey)  
**Author:** Niko Pueringer / Corridor Digital  
**License:** CC BY-NC-SA 4.0 (non-commercial)

---

## 1. What Is It?

CorridorKey is an **AI-powered green screen keyer** for professional VFX pipelines. Unlike traditional chroma keyers that struggle with semi-transparent pixels (hair, motion blur, out-of-focus edges), CorridorKey uses a neural network to physically *unmix* the foreground from the green screen — producing clean straight-color foreground and linear alpha channels.

**Runs 100% locally.** No cloud, no API calls.

---

## 2. Project At a Glance

| Metric | Value |
|---|---|
| **Total Python LoC** | ~6,264 |
| **Python version** | ≥3.10 |
| **Package manager** | `uv` (modern pip replacement) |
| **Build system** | Hatchling |
| **Linter/Formatter** | Ruff |
| **Test framework** | Pytest (6 test files, ~53 tests) |
| **CI** | GitHub Actions (lint + test on Python 3.10 & 3.13) |
| **Git history** | ~40 commits, community PRs merged |

---

## 3. Architecture Overview

```
┌──────────────────────────────────────────────────────┐
│                    CLI Layer                          │
│  corridorkey_cli.py (322 lines)                      │
│  Interactive wizard, arg parsing, env config         │
├──────────────────────────────────────────────────────┤
│                Pipeline Layer                        │
│  clip_manager.py (918 lines)                         │
│  Clip scanning, organization, orchestration          │
│  Calls into all 3 inference modules below            │
├──────────────┬───────────────┬────────────────────────┤
│ CorridorKey  │  GVM (opt.)   │ VideoMaMa (opt.)      │
│ Module       │  gvm_core/    │ VideoMaMa...Module/   │
│ (core keyer) │  Alpha hints  │ Alpha hints           │
│ 539 lines    │  280 lines    │ 1,271 lines           │
├──────────────┴───────────────┴────────────────────────┤
│              Shared Utilities                         │
│  device_utils.py (71 lines) — CUDA > MPS > CPU       │
│  color_utils.py (318 lines) — sRGB/Linear, despill   │
└──────────────────────────────────────────────────────┘
```

### Core Model: `GreenFormer`

- **Backbone:** `timm` Hiera model (`hiera_base_plus_224`), patched to accept 4 channels (RGB + alpha hint)
- **Decoders:** Two `DecoderHead` instances — one for alpha (1ch), one for foreground (3ch) — using multiscale feature fusion
- **Refiner:** `CNNRefinerModule` — dilated residual CNN that takes the original RGB + coarse predictions and outputs additive delta logits to fix macro-blocking artifacts
- **Inference resolution:** Strictly 2048×2048 (auto-scales input, runs model, scales back)
- **VRAM requirement:** ~22.7 GB (minimum 24GB GPU)

### Optional Modules

| Module | Purpose | VRAM | Notes |
|---|---|---|---|
| **GVM** | Automatic alpha hint generation | ~80 GB | Based on Stable Video Diffusion, fully automatic |
| **VideoMaMa** | Mask-conditioned alpha hints | ~80 GB+ | Requires user-drawn rough mask, more controllable |

Both are third-party research code (CC BY-NC-SA / CC BY-NC licensed) repackaged as sub-modules.

---

## 4. Code Quality Assessment

### ✅ Strengths

1. **Clean separation of concerns** — CLI (`corridorkey_cli.py`) is fully separated from pipeline logic (`clip_manager.py`), which is separated from model code (`CorridorKeyModule/`). Each can be imported independently.

2. **Professional color math** — `color_utils.py` implements proper piecewise sRGB transfer functions (not just gamma 2.2 approximation), correct premultiplication, luminance-preserving despill, and proper compositing formulas. Well-documented.

3. **Robust device handling** — `device_utils.py` provides centralized device resolution with a clear priority chain (CLI flag > env var > auto-detect), proper validation, and meaningful error messages.

4. **Good test coverage** — 6 test files covering color math, device utils, clip manager, inference engine, gamma consistency, and import verification. Tests run in seconds without GPU.

5. **CI pipeline** — GitHub Actions runs lint (ruff format + check) and tests across Python 3.10 and 3.13 on every PR.

6. **Modern tooling** — Uses `uv` for dependency management, `pyproject.toml` for project config, `ruff` for linting, proper type hints throughout.

7. **Excellent documentation** — Detailed README, CONTRIBUTING.md, LLM_HANDOVER.md (architecture guide for AI assistants), and inline docstrings.

8. **Smart .gitignore** — Properly excludes model weights (*.pth, *.safetensors), checkpoint directories, and virtual environments while keeping `.gitkeep` files.

### ⚠️ Weaknesses / Areas for Improvement

1. **`clip_manager.py` is a monolith** — At 918 lines with 21 functions/classes, it handles scanning, organizing, GVM invocation, VideoMaMa invocation, AND CorridorKey inference. Could benefit from being split into separate modules (scanner, organizer, inference runner).

2. **`VideoMaMaInferenceModule/pipeline.py` is huge** — 1,070 lines. This is upstream research code, but it's the single largest file and hard to maintain.

3. **Hardcoded paths** — `clip_manager.py` contains hardcoded Windows drive mappings (`V:\\` → `/mnt/ssd-storage`). This is clearly a Corridor Digital internal convention that won't apply to outside users.

4. **`sys.path` manipulation** — `VideoMaMaInferenceModule/inference.py` appends to `sys.path` at runtime to work around import issues. The code comments acknowledge this is a workaround.

5. **No GPU tests in CI** — The CI skips all GPU-marked tests. Core inference logic can only be tested locally with hardware. This is understandable but means the most critical code path (actual inference) has no automated validation.

6. **Mixed print/logging** — Some modules use `logging` properly, while others (especially VideoMaMa) use bare `print()` statements.

7. **No type checking** — Despite good type hints, there's no `mypy` or `pyright` in the CI pipeline or dev dependencies.

---

## 5. File Inventory

### Root-Level Source Files

| File | Lines | Role |
|---|---|---|
| `clip_manager.py` | 918 | Main pipeline orchestrator |
| `corridorkey_cli.py` | 322 | CLI wizard + argument parsing |
| `device_utils.py` | 71 | Cross-platform device selection |
| `test_vram.py` | 18 | Manual GPU smoke test |

### CorridorKeyModule (Core Engine)

| File | Lines | Role |
|---|---|---|
| `core/model_transformer.py` | 296 | GreenFormer neural network |
| `inference_engine.py` | 225 | CorridorKeyEngine (load model, process frames) |
| `core/color_utils.py` | 318 | Color space math & compositing |

### GVM Module (Optional)

| File | Lines | Role |
|---|---|---|
| `wrapper.py` | 281 | GVMProcessor wrapper |
| `gvm/models/unet_spatio_temporal_condition.py` | 629 | U-Net model (upstream) |
| `gvm/pipelines/pipeline_gvm.py` | 246 | GVM pipeline (upstream) |

### VideoMaMa Module (Optional)

| File | Lines | Role |
|---|---|---|
| `pipeline.py` | 1,070 | Full inference pipeline (upstream) |
| `inference.py` | 202 | Entry point wrapper |

### Tests

| File | Lines | Coverage Area |
|---|---|---|
| `test_color_utils.py` | 541 | Color math (sRGB, premul, despill, compositing) |
| `test_clip_manager.py` | 292 | Clip scanning, organization, path mapping |
| `test_inference_engine.py` | 171 | Engine initialization, frame processing |
| `test_device_utils.py` | 172 | Device detection, validation |
| `test_gamma_consistency.py` | 150 | Roundtrip gamma correctness |
| `test_imports.py` | 22 | Module import smoke tests |

---

## 6. Dependencies

### Core (Always Required)
- `torch 2.9.1` + `torchvision` — Neural network inference
- `timm` — Hiera backbone model
- `opencv-python` — Image/EXR I/O, resizing
- `numpy`, `tqdm`, `Pillow`

### GVM Alpha Hints (Optional)
- `diffusers`, `transformers`, `accelerate`, `peft` — Stable Video Diffusion stack
- `av`, `PIMS`, `imageio`, `matplotlib`

### VideoMaMa Alpha Hints (Optional)
- `einops` — Tensor operations

### Dev
- `pytest`, `pytest-cov`, `ruff`

> **Note:** The `uv.lock` file is 465KB — dependency tree is large due to the diffusion model stack.

---

## 7. Hardware Requirements Summary

| Component | VRAM | GPU Examples |
|---|---|---|
| **CorridorKey** (required) | ~22.7 GB | RTX 3090, 4090, 5090 |
| **GVM** (optional) | ~80 GB | A100, RTX Pro 6000 |
| **VideoMaMa** (optional) | ~80 GB+ | A100, RTX Pro 6000 |
| **MPS (Mac)** | Experimental | Apple Silicon (M1+), expect slowness |

---

## 8. What's Needed to Run It

1. **Install `uv`:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```

3. **Download model weights (~300MB):**
   - [CorridorKey_v1.0.pth](https://huggingface.co/nikopueringer/CorridorKey_v1.0/resolve/main/CorridorKey_v1.0.pth) → `CorridorKeyModule/checkpoints/CorridorKey.pth`

4. **Run:**
   ```bash
   ./CorridorKey_DRAG_CLIPS_HERE_local.sh <video_or_folder>
   ```

5. **For Mac (experimental):**
   ```bash
   export PYTORCH_ENABLE_MPS_FALLBACK=1
   ```

---

## 9. Overall Verdict

**This is a well-engineered, well-documented project** for a first open-source release by a VFX studio (Corridor Digital). The code quality is above average for ML/research code — it has proper testing, CI, linting, type hints, and clean separation between reusable library code and CLI tooling.

The main limitation is purely **hardware** — you need a beefy NVIDIA GPU to run it. The codebase itself is solid, maintainable, and clearly structured for community contributions.

| Category | Rating |
|---|---|
| Code Quality | ⭐⭐⭐⭐ |
| Documentation | ⭐⭐⭐⭐⭐ |
| Test Coverage | ⭐⭐⭐⭐ |
| Architecture | ⭐⭐⭐⭐ |
| Accessibility | ⭐⭐ (hardware barrier) |
| Community Readiness | ⭐⭐⭐⭐⭐ |
