# FO4DSMPLX — FreeOrbit4D + SMPL-X (Human-Only)

Training-free **camera redirection** for monocular videos with **one dynamic human** and an assumed-static background. FO4DSMPLX replaces FreeOrbit4D’s SV4D / multi-view object-completion path with a **SMPL-X mesh foreground** aligned into the monocular 4D proxy, then depth-conditioned video diffusion (Wan2.2-VACE).

## Pipeline overview

```text
Stage 0   Direct prep          images + masks → prepared frames
Stage 1A  Geometry             SMPLest-X → canonicalize → monocular lift
                               → ViTPose Pass-1 Sim(3) align → dense SMPL-X proxy
Stage 1B  Rendering            mesh-mask FG + splat BG novel views
Stage 2   Video                Wan2.2-VACE depth-conditioned generation
```

| Stage | Role |
|-------|------|
| **0** | Resize / pack `{frame}_original.png` + FG mask (no SV4D) |
| **1A** | Estimate SMPL-X (SMPLest-X), lift scene with **VGGT-Omega** (default) or **PAGE-4D/DPG**, align mesh→world with ViTPose joints, build dense FG proxy |
| **1B** | Render RGB + depth along an arc / custom trajectory |
| **2** | Refine with Wan2.2-VACE-Fun-A14B → `output_video.mp4` |

FG/BG split is **mask_only** only. SMPL-X backend is **SMPLest-X** only.

See [docs/pipeline.md](docs/pipeline.md) for artifact paths and I/O.

## Hardware

- Linux + NVIDIA GPU
- **≥ ~46 GB VRAM** recommended for Stage 2 (Wan2.2 A14B); Stage 1 can run on less with care
- Disk: roughly **~100+ GB** for checkpoints (Wan dominates) + SMPLest-X (~8 GB) + Omega/DPG/ViTPose
- Stack: **Python 3.10**, **PyTorch 2.4.0**, **CUDA 12.1**, xformers as in `setup_env.sh`

## Inference time (order of magnitude)

On a high-end GPU (e.g. A100/H100 class), for a **45-frame** clip:

| Stage | Typical range |
|-------|----------------|
| Stage 0 prep | minutes |
| SMPLest-X estimate + canonicalize | ~10–40 min |
| Monocular lift (Omega) | ~5–20 min |
| Align + proxy | ~5–20 min |
| Render | ~5–15 min |
| Stage 2 Wan (36 steps) | **often 1–3+ hours** (dominates wall time) |

Times vary with resolution, VRAM offload mode, TeaCache, and I/O.

## Installation

```bash
git clone --recursive <YOUR_FO4DSMPLX_REPO_URL>.git
cd FO4DSMPLX
bash setup_env.sh
conda activate freeorbit4d   # or the env name created by setup_env.sh

# Vendors used by SMPLest-X / ViTPose
bash scripts/install_vendor_deps.sh
bash scripts/install_vitpose_deps.sh

# Weights (not shipped in the zip / git tree)
bash download_checkpoints.sh required
bash scripts/download_smplx_checkpoints.sh
```

**Notes**

- **VGGT-Omega** is gated on Hugging Face: accept terms at [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega), then `huggingface-cli login`.
- **SMPL-X body models** require registration at [https://smpl-x.is.tue.mpg.de/](https://smpl-x.is.tue.mpg.de/). Place files under `third_party/SMPLest-X/human_models/...` as described by `scripts/download_smplx_checkpoints.sh`.
- Optional: `bash download_checkpoints.sh sam2` for interactive own-video masks.
- Optional Page4D lift: ensure DPG weights via `bash download_checkpoints.sh dpg`, then set `stage_1.background.lifting_backend: page4d_dpg`.

## Quick start (demos)

Demos ship under `demo/{scene}/{images,masks}` (45 frames):

```bash
# Breakdance
python run_pipeline.py full --config configs/scenes/breakdance.yaml

# Run1
python run_pipeline.py full --config configs/scenes/run1.yaml
```

Output video:

```text
outputs/rendering/<scene>/<trajectory>/inference/output_video.mp4
```

Per-stage:

```bash
python run_pipeline.py stage_0 --config configs/scenes/breakdance.yaml
python run_pipeline.py stage_1a_smplx --config configs/scenes/breakdance.yaml
python run_pipeline.py stage_1b --config configs/scenes/breakdance.yaml
python run_pipeline.py stage_2 --config configs/scenes/breakdance.yaml
```

Convenience wrappers: `scripts/templates/run_smplx_full_pipeline.sh`.

## Run on your own video

1. Extract ~45 frames at **832×480** (or let Stage 0 resize) with a single human FG.
2. Annotate masks (SAM2 Gradio UI): `python scripts/prep_interactive_mask.py` (requires SAM2 checkpoint).
3. Place data under `data/user/<scene>/{images,masks}`.
4. Copy `configs/scenes/_template_smplx.yaml` → `configs/user/<scene>.yaml` and set paths.
5. `python run_pipeline.py full --config configs/user/<scene>.yaml`

## Important config knobs

Defaults live in [`configs/default.yaml`](configs/default.yaml).

| Key | Default | Notes |
|-----|---------|--------|
| `stage_1.background.lifting_backend` | `vggt_omega` | or `page4d_dpg` |
| `stage_1.background.fg_bg_split_mode` | `mask_only` | only supported mode |
| `stage_1.smplx.backend` | `smplest_x` | only supported backend |
| `stage_1.smplx.canonicalize.remove_root_rot` | `true` | better Pass-2 temporal smoothing |
| `stage_1.smplx.align.source` | `canon` | use canonical meshes for Sim(3) |
| `stage_1.smplx.align.joint_source` | `vitpose` | Pass-1 joints |
| `stage_1.smplx.align.temporal` | enabled | Pass-2 refine; see commented recipe at top of `default.yaml` |
| `stage_1.rendering.fg_compositing` | `mesh_mask` | mesh FG + splat BG |

## Acknowledgements

FO4DSMPLX is a human-only SMPL-X extension of [FreeOrbit4D](https://github.com/VVeiCao/FreeOrbit4D/tree/main) that incorporates several open-source projects and foundation models. We thank the authors of [SMPLest-X](https://github.com/MotrixLab/SMPLest-X), [SMPL-X](https://github.com/vchoutas/smplx), [ViTPose](https://github.com/vitae-transformer/vitpose), [VGGT-Omega](https://github.com/facebookresearch/vggt-omega), [PAGE-4D](https://github.com/kaichen-z/PAGE4D), [Wan2.2-VACE-Fun-A14B](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), [PyTorch3D](https://github.com/facebookresearch/pytorch3d), and [SAM2](https://github.com/facebookresearch/sam2).

Apache-2.0 — see [LICENSE](LICENSE).
