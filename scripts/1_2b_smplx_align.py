#!/usr/bin/env python3
"""SMPL-X mesh alignment to DPG monocular foreground (joint RANSAC Umeyama)."""

import os
import sys
import argparse

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.smplx_alignment import SMPLXMeshAligner
from utils.args import create_base_parser, merge_args_with_config


def create_parser():
    parser = create_base_parser('Step 1.2b: SMPL-X mesh alignment (Sim3 to DPG world)')
    parser.add_argument(
        '--folder',
        type=str,
        help='Prepared data directory (default: project.output_prepared)',
    )
    parser.add_argument('--no_ransac', action='store_true', help='Use dense Umeyama only')
    parser.add_argument('--no_debug', action='store_true', help='Skip debug overlays/PLY')
    parser.add_argument(
        '--joint_source',
        choices=['projected', 'vitpose'],
        help='Sparse-joint correspondence source',
    )
    parser.add_argument('--vitpose_repo_root', type=str, help='Path to vendored official ViTPose repo')
    parser.add_argument('--vitpose_config', type=str, help='ViTPose config path')
    parser.add_argument('--vitpose_checkpoint', type=str, help='ViTPose checkpoint path')
    parser.add_argument('--vitpose_device', type=str, help='ViTPose inference device')
    parser.add_argument(
        '--vitpose_bbox_source',
        choices=['raw', 'processed'],
        help='Which SMPL-X bbox to feed into ViTPose',
    )
    parser.add_argument('--joint_score_threshold', type=float, help='Minimum 2D keypoint confidence')
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    config = merge_args_with_config(args)

    folder = args.folder or config.get('project.output_prepared')
    if not folder:
        raise ValueError('Must specify --folder or project.output_prepared in config')

    if args.no_ransac:
        config.update('stage_1.smplx.align.ransac', False)
    if args.no_debug:
        config.update('stage_1.smplx.align.export_debug', False)
    if args.joint_source:
        config.update('stage_1.smplx.align.joint_source', args.joint_source)
    if args.vitpose_repo_root:
        config.update('stage_1.smplx.align.vitpose.repo_root', args.vitpose_repo_root)
    if args.vitpose_config:
        config.update('stage_1.smplx.align.vitpose.config_path', args.vitpose_config)
    if args.vitpose_checkpoint:
        config.update('stage_1.smplx.align.vitpose.checkpoint_path', args.vitpose_checkpoint)
    if args.vitpose_device:
        config.update('stage_1.smplx.align.vitpose.device', args.vitpose_device)
    if args.vitpose_bbox_source:
        config.update('stage_1.smplx.align.vitpose.bbox_source', args.vitpose_bbox_source)
    if args.joint_score_threshold is not None:
        config.update('stage_1.smplx.align.joint_score_threshold', args.joint_score_threshold)

    aligner = SMPLXMeshAligner.from_config(config)
    aligner.align_all_frames(
        data_dir=folder,
        num_frames=config.get('common.num_frames'),
    )


if __name__ == '__main__':
    main()
