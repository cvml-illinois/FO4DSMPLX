# Scripts index (FO4DSMPLX)

## Core stage scripts

| Script | Role |
|--------|------|
| `0_1b_direct_preparation.py` | Stage 0 direct prep |
| `1_2a_smplx.py` | SMPLest-X estimation |
| `1_2a_smplx_canonicalize.py` | Canonical mesh export |
| `1_1_run_background.py` | Monocular lift (Omega / Page4D) |
| `1_2b_smplx_align.py` | Pass-1 (+ Pass-2) Sim(3) align |
| `1_2c_build_smplx_proxy.py` | Dense FG proxy |
| `1_3_cam_traj.py` | Interactive / custom trajectories |
| `1_4_rendering.py` | Novel-view RGB/depth |
| `2_0_Wan2.2-VACE-Fun-A14B.py` | Stage 2 video |
| `prep_interactive_mask.py` | SAM2 mask UI for own video |
| `check_install.py` | Install / checkpoint sanity |

## Templates

See `scripts/templates/run_smplx_full_pipeline.sh` and related SMPLest-X runners.

## Downloads / install

- `download_checkpoints.sh` (repo root)
- `scripts/download_smplx_checkpoints.sh`
- `scripts/download_vggt_omega_checkpoint.sh`
- `scripts/install_vendor_deps.sh`
- `scripts/install_vitpose_deps.sh`
- `scripts/install_flash_attn.sh`
