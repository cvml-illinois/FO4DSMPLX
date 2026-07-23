#!/usr/bin/env python3
"""
Pipeline execution entrypoint for automated workflow management.

Pipeline choices (human-only SMPL-X):
  stage_0       Stage 0: direct preparation (images + masks)
  stage_1a / stage_1a_smplx  Stage 1A: smplx -> monocular -> smplx_align -> build_proxy
  stage_1_smplx_finish       Finish: build_proxy -> render -> video
  stage_1b      Stage 1B: rendering
  stage_1       Complete Stage 1 (1A + 1B)
  stage_2       Stage 2: Wan2.2 video generation
  full          End-to-end pipeline (0 -> 1 -> 2)

--resume_from values:
  stage_0:  multiview | preparation
  stage_1a: foreground | background | smplx | align
            (human_only) smplx | monocular | smplx_align
  stage_1a_smplx: smplx | monocular | smplx_align
  stage_1:  foreground | background | smplx | align | render
  full:     multiview | preparation | foreground | background | smplx | align | render | video

Examples:
------------------------------------------------------------------

1. Point-cloud processing
   python run_pipeline.py stage_1a --config configs/scenes/breakdance.yaml

2. Rendering
   python run_pipeline.py stage_1b --config configs/scenes/breakdance.yaml

3. Video generation
   python run_pipeline.py full --config configs/scenes/robot.yaml --resume_from background

4. Complete Stage 1 flow
   python run_pipeline.py stage_1 --config configs/scenes/run1_yaw_-120.yaml --resume_from background

5. End-to-end flow
python run_pipeline.py full --config configs/scenes/unitree6.yaml && python run_pipeline.py full --config configs/scenes/unitree7.yaml
export CUDA_VISIBLE_DEVICES=1
   python run_pipeline.py full --config configs/eval/car-roundabout_yaw_-120.yaml --resume_from video --trajectory_json original_global_camera.json
   cp outputs/rendering/lecun2/arc_yaw_-120_scale_1p0/inference/reference_image.png outputs/rendering/lecun2/test2/inference/reference_image.png
   python run_pipeline.py full --config configs/scenes/car-roundabout-camel.yaml --resume_from render --trajectory_json test2.json

   python run_pipeline.py full --config configs/scenes/lecun4.yaml --resume_from render --trajectory_json test1.json
   python run_pipeline.py full --config configs/eval/bear_yaw_-120.yaml --resume_from render --trajectory_json test_1.json

   python run_pipeline.py full --config configs/eval/parkour_yaw_-120.yaml --resume_from render --trajectory_json round_1.json


6. Resume from a step
   python run_pipeline.py stage_1a --config configs/scenes/breakdance.yaml --resume_from align

7. Debug mode with fewer frames
   python run_pipeline.py stage_1a --config configs/scenes/breakdance.yaml --num_frames 3
"""

import sys
import argparse
from pathlib import Path

# Add the project root to PYTHONPATH.
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.vendor_path import ensure_vendor_path
ensure_vendor_path(project_root)

from utils.env_check import require_freeorbit4d_deps
require_freeorbit4d_deps()

from utils.config import Config
from utils.logging import setup_logger
from utils.seed import resolve_seed, set_global_seed
from pipeline.stage_0_pipeline import Stage0Pipeline
from pipeline.stage_1a_smplx_pipeline import Stage1ASmplxPipeline
from pipeline.stage_1b_rendering_pipeline import Stage1BRenderingPipeline
from pipeline.stage_1_pipeline import Stage1Pipeline
from pipeline.stage_1_smplx_finish_pipeline import Stage1SmplxFinishPipeline
from pipeline.stage_2_pipeline import Stage2VideoPipeline
from pipeline.full_pipeline import FullPipeline
from core.stage_1a_artifacts import create_stage_1a_pipeline

logger = setup_logger('pipeline')


def resolve_stage_1a_pipeline(config: Config):
    """Return Stage 1A pipeline (default VGGT path vs SMPL-X human path)."""
    return create_stage_1a_pipeline(config)


def create_parser():
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        description='Pipeline execution tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Point-cloud processing
  python run_pipeline.py stage_1a --config configs/scenes/breakdance.yaml
  
  # Rendering
  python run_pipeline.py stage_1b --config configs/scenes/breakdance.yaml
  
  # Video generation
  python run_pipeline.py stage_2 --config configs/scenes/breakdance.yaml
  
  # Full pipeline
  python run_pipeline.py full --config configs/scenes/breakdance.yaml

See the module docstring for more details.
        """
    )
    
    # Pipeline selection.
    parser.add_argument(
        'pipeline',
        choices=['stage_0', 'stage_1a', 'stage_1a_smplx', 'stage_1_smplx_finish', 'stage_1b', 'stage_1', 'stage_2', 'full'],
        help='''Pipeline to run:
  stage_0              - Stage 0 (multiview+prep or direct prep)
  stage_1a             - Stage 1A (auto: VGGT or SMPL-X human from config)
  stage_1a_smplx       - Stage 1A SMPL-X human (smplx -> monocular -> smplx_align -> build_proxy)
  stage_1_smplx_finish - SMPL-X finish (build_proxy -> render -> video)
  stage_1b             - Stage 1B (1_4 rendering)
  stage_1              - Complete Stage 1 (1A + 1B)
  stage_2              - Stage 2 (2_0 video generation)
  full                 - End-to-end pipeline (0 -> 1 -> 2)'''
    )
    
    # Config file.
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to the YAML config file'
    )
    
    # Resume.
    parser.add_argument(
        '--resume_from',
        type=str,
        metavar='STEP',
        help='''Resume from a specific step:
  stage_0:  multiview | preparation
  stage_1a: foreground | background | smplx | align
            (human_only) smplx | monocular | smplx_align
  stage_1a_smplx: smplx | monocular | smplx_align
  stage_1:  foreground | background | smplx | align | render
            (human_only) smplx | monocular | smplx_align | render
  full:     multiview | preparation | ... | video'''
    )
    
    # Common arguments.
    parser.add_argument('--num_frames', type=int, help='Number of frames to process for debugging')
    parser.add_argument('--seed', type=int, help='Random seed overriding common.seed in the config')
    
    # Stage 1A arguments.
    parser.add_argument(
        '--reconstruction_backend',
        type=str,
        choices=['vggt', 'vggt_omega'],
        help='Foreground reconstruction backend (overrides config)',
    )
    parser.add_argument(
        '--lifting_backend',
        type=str,
        choices=['page4d_dpg', 'vggt_omega'],
        help='Monocular scene lifting backend (overrides config)',
    )
    parser.add_argument(
        '--fg_bg_split_mode',
        type=str,
        choices=['mask_only', 'fusion'],
        help='FG/BG split mode for monocular lifting (overrides config)',
    )
    parser.add_argument(
        '--vggt_omega_checkpoint',
        type=str,
        help='VGGT-Omega checkpoint .pt path (overrides config)',
    )

    parser.add_argument(
        '--fg_compositing',
        type=str,
        choices=['mesh_mask', 'mesh_mask_partial'],
        help='FG depth compositing: mesh+BG (mesh_mask) or mesh+partial-FG+BG (mesh_mask_partial)',
    )

    # Stage 1B / Stage 1 arguments.
    parser.add_argument('--trajectory_json', type=str, 
                       help='Trajectory JSON file for stage_1b or stage_1')
    parser.add_argument('--arc_angle', type=float,
                       help='Arc trajectory angle in degrees, overriding the config')
    parser.add_argument('--arc_radius_scale', type=float,
                       help='Arc trajectory radius scale, overriding the config')
    
    # Stage 2 arguments.
    parser.add_argument('--trajectory_name', type=str,
                       help='Trajectory subdirectory name for stage_2, for example arc_yaw_-120_scale_1p0')
    
    return parser


def main():
    """Run the selected pipeline."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Load config.
    config = Config(args.config)
    
    # Override config values from CLI arguments.
    if args.num_frames is not None:
        config.update('common.num_frames', args.num_frames)
    if args.seed is not None:
        config.update('common.seed', args.seed)
        config.update('stage_2.seed', args.seed)
    if args.arc_angle is not None:
        config.update('stage_1.rendering.arc_angle', args.arc_angle)
    if args.arc_radius_scale is not None:
        config.update('stage_1.rendering.arc_radius_scale', args.arc_radius_scale)
    if args.reconstruction_backend is not None:
        config.update('stage_1.foreground.reconstruction_backend', args.reconstruction_backend)
    if args.lifting_backend is not None:
        config.update('stage_1.background.lifting_backend', args.lifting_backend)
    if args.fg_bg_split_mode is not None:
        config.update('stage_1.background.fg_bg_split_mode', args.fg_bg_split_mode)
    if args.vggt_omega_checkpoint is not None:
        config.update('stage_1.foreground.vggt_omega.checkpoint', args.vggt_omega_checkpoint)
    if getattr(args, 'fg_compositing', None) is not None:
        config.update('stage_1.rendering.fg_compositing', args.fg_compositing)

    trajectory_name = args.trajectory_name
    if not trajectory_name and args.trajectory_json:
        trajectory_name = Path(args.trajectory_json).stem
        logger.info(f"Derived trajectory name from trajectory_json: {trajectory_name}")

    seed = resolve_seed(config)
    deterministic = bool(config.get('common.deterministic', False))
    set_global_seed(seed, deterministic=deterministic)
    
    logger.info("=" * 60)
    logger.info(f"Pipeline: {args.pipeline}")
    logger.info(f"Config file: {args.config}")
    logger.info(f"Seed: {seed} (deterministic={deterministic})")
    if args.resume_from:
        logger.info(f"Resume mode: starting from '{args.resume_from}'")
    logger.info("=" * 60)
    
    # Run the selected pipeline.
    try:
        if args.pipeline == 'stage_0':
            pipeline = Stage0Pipeline(config)
            pipeline.run(resume_from=args.resume_from)
            
        elif args.pipeline == 'stage_1a':
            pipeline = resolve_stage_1a_pipeline(config)
            pipeline.run(resume_from=args.resume_from)

        elif args.pipeline == 'stage_1a_smplx':
            config.update('stage_1.smplx.enabled', True)
            config.update('stage_1.smplx.pipeline_mode', 'human_only')
            pipeline = Stage1ASmplxPipeline(config)
            pipeline.run(resume_from=args.resume_from)

        elif args.pipeline == 'stage_1_smplx_finish':
            config.update('stage_1.smplx.enabled', True)
            pipeline = Stage1SmplxFinishPipeline(config)
            pipeline.run(
                resume_from=args.resume_from,
                trajectory_json=args.trajectory_json,
                trajectory_name=trajectory_name,
            )
            
        elif args.pipeline == 'stage_1b':
            if args.resume_from:
                logger.warning("stage_1b has only one step; ignoring --resume_from")
            pipeline = Stage1BRenderingPipeline(config)
            pipeline.run(
                trajectory_json=args.trajectory_json,
                trajectory_name=trajectory_name,
            )
            
        elif args.pipeline == 'stage_1':
            pipeline = Stage1Pipeline(config)
            pipeline.run(
                resume_from=args.resume_from,
                trajectory_json=args.trajectory_json
            )
            
        elif args.pipeline == 'stage_2':
            if args.resume_from:
                logger.warning("stage_2 has only one step; ignoring --resume_from")
            pipeline = Stage2VideoPipeline(config)
            pipeline.run(trajectory_name=trajectory_name)
            
        elif args.pipeline == 'full':
            pipeline = FullPipeline(config)
            pipeline.run(
                resume_from=args.resume_from,
                trajectory_json=args.trajectory_json,
                trajectory_name=trajectory_name
            )
        
        logger.info("\n✅ Pipeline completed successfully.")
        
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}")
        logger.info("\n💡 Tips:")
        logger.info("  - Check that the config file is correct")
        logger.info("  - Check that the input data exists")
        raise


if __name__ == '__main__':
    main()
