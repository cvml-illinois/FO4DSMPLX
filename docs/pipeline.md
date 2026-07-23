# FO4DSMPLX pipeline I/O

Human-only path. Config gate: `stage_1.smplx.pipeline_mode: human_only` with `stage_0.preparation.mode: direct`.

## Stage 0 — preparation

**Inputs:** `project.input_images`, `project.input_masks`  
**Outputs:** `project.output_prepared` / `{frame_id}/`

- `{frame}_original.png`
- `masks/{frame}_foreground_mask.png` (and related mask names)

No SV4D multiview views are written.

## Stage 1A — SMPL-X geometry

Steps: `smplx` → `monocular` → `smplx_align` → `build_proxy`

| Step | Script | Key outputs under prepared/ |
|------|--------|------------------------------|
| smplx | `scripts/1_2a_smplx.py` (+ canonicalize) | `{frame}/smplx/{frame}_smplx.npz`, optional `*_canon.npz` / `.ply` |
| monocular | `scripts/1_1_run_background.py` | `{frame}_foreground_1_view.npz`, `global_background.ply`, `global_camera.json` |
| smplx_align | `scripts/1_2b_smplx_align.py` | `{frame}_smplx_world.npz` / `.ply`, `smplx/debug/` |
| build_proxy | `scripts/1_2c_build_smplx_proxy.py` | `{frame}_foreground_smplx_proxy.npz` |

Monocular lift backends (`stage_1.background.lifting_backend`):

- `vggt_omega` (default)
- `page4d_dpg`

FG/BG labeling uses **mask_only** (dilated SAM/FG mask).

## Stage 1B — rendering

**Script:** `scripts/1_4_rendering.py`  
**Outputs:** `outputs/rendering/{scene}/{trajectory}/` RGB + depth sequences.

Default FG compositing: `mesh_mask` (rasterized SMPL-X mesh FG + splat BG).

## Stage 2 — video

**Script:** `scripts/2_0_Wan2.2-VACE-Fun-A14B.py`  
**Output:** `.../inference/output_video.mp4`

## Orchestration

```bash
python run_pipeline.py full --config configs/scenes/breakdance.yaml
python run_pipeline.py stage_1a_smplx --config configs/scenes/breakdance.yaml --resume_from monocular
```
