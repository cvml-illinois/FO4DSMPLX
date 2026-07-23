#!/usr/bin/env python3
"""Canonicalize SMPL-X camera meshes (pelvis center + optional root-rot removal).

Writes ``{frame}/smplx/{frame}_smplx_canon.npz`` (+ optional PLY) and clip-level
size stats at ``prepared/smplx/canonicalize_size_stats.json``.

Examples:
  python scripts/1_2a_smplx_canonicalize.py --config configs/scenes/kick.yaml
  python scripts/1_2a_smplx_canonicalize.py --folder outputs/prepared/kick --num_frames 8
  python scripts/1_2a_smplx_canonicalize.py --config configs/scenes/kick.yaml --keep_root_rot
"""

import os
import sys
import argparse

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.smplx_canonicalize import SmplxCanonicalizer
from utils.args import create_base_parser, merge_args_with_config


def create_parser():
    parser = create_base_parser(
        'Canonicalize SMPL-X meshes (pelvis center + optional R_root^{-1})'
    )
    parser.add_argument('--folder', type=str, help='Prepared data directory')
    parser.add_argument(
        '--keep_root_rot',
        action='store_true',
        help='Disable root-rotation removal (overrides config remove_root_rot=true)',
    )
    parser.add_argument(
        '--no_ply',
        action='store_true',
        help='Skip writing {frame}_smplx_canon.ply',
    )
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    config = merge_args_with_config(args)
    folder = args.folder or config.get('project.output_prepared')
    if not folder:
        raise ValueError('Must specify --folder or project.output_prepared in config')

    canonicalizer = SmplxCanonicalizer.from_config(config)
    if args.keep_root_rot:
        canonicalizer.remove_root_rot = False
    if args.no_ply:
        canonicalizer.export_ply = False

    canonicalizer.run(folder, num_frames=config.get('common.num_frames'))


if __name__ == '__main__':
    main()
