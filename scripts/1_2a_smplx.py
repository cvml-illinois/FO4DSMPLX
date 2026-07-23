#!/usr/bin/env python3
"""SMPL-X sequence estimation via SMPLest-X."""

import os
import sys
import argparse

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.vendor_path import ensure_vendor_path
ensure_vendor_path()

from core.smplx_sequence_backend import backend_display_name, create_smplx_backend, get_smplx_backend_name
from utils.args import create_base_parser, merge_args_with_config


def create_parser():
    parser = create_base_parser('Step 1.2a: SMPL-X sequence estimation')

    parser.add_argument(
        '--folder',
        type=str,
        required=False,
        help='Data directory, defaults to project.output_prepared from config',
    )
    parser.add_argument(
        '--backend',
        choices=['smplest_x'],
        help='Override stage_1.smplx.backend from config',
    )
    parser.add_argument('--no_refine_poses', action='store_true',
                        help='Skip per-frame pose refinement (SMPLest-X backend only)')
    parser.add_argument('--refine_poses', action='store_true',
                        help='Enable per-frame pose refinement after shared beta (SMPLest-X only)')
    parser.add_argument('--no_shared_beta', action='store_true',
                        help='Keep per-frame raw beta (SMPLest-X backend only)')
    parser.add_argument('--shared_beta_method', choices=['median', 'mean'],
                        help='Shared shape aggregation method (SMPLest-X backend only)')
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()

    config = merge_args_with_config(args)
    folder = args.folder if args.folder else config.get('project.output_prepared')

    if not folder:
        raise ValueError('Must specify data directory via --folder or project.output_prepared in config')

    if args.backend:
        config.update('stage_1.smplx.backend', args.backend)
    if args.no_refine_poses:
        config.update('stage_1.smplx.refine_poses', False)
    if args.refine_poses:
        config.update('stage_1.smplx.refine_poses', True)
        config.update('stage_1.smplx.use_shared_beta', True)
    if args.no_shared_beta:
        config.update('stage_1.smplx.use_shared_beta', False)
        config.update('stage_1.smplx.refine_poses', False)
    if args.shared_beta_method:
        config.update('stage_1.smplx.shared_beta_method', args.shared_beta_method)

    config.update('stage_1.smplx.enabled', True)

    backend = get_smplx_backend_name(config)
    print(f'SMPL-X backend: {backend} ({backend_display_name(config)})')

    estimator = create_smplx_backend(config)
    process_kwargs = dict(
        data_dir=folder,
        num_frames=config.get('common.num_frames'),
        allow_partial_fits=config.get('stage_1.smplx.allow_partial_fits', False),
    )
    estimator.process_all_frames(**process_kwargs)


if __name__ == '__main__':
    main()
