#!/usr/bin/env python3
"""Build geometry-complete FG proxies from aligned SMPL-X world meshes."""

import os
import sys
import argparse

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.smplx_proxy import SmplxProxyBuilder
from utils.args import create_base_parser, merge_args_with_config


def create_parser():
    parser = create_base_parser('Step 1.2c: build SMPL-X geometry-complete FG proxy')
    parser.add_argument('--folder', type=str, help='Prepared data directory')
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    config = merge_args_with_config(args)
    folder = args.folder or config.get('project.output_prepared')
    if not folder:
        raise ValueError('Must specify --folder or project.output_prepared')

    builder = SmplxProxyBuilder.from_config(config)
    builder.build_all_frames(folder, num_frames=config.get('common.num_frames'))


if __name__ == '__main__':
    main()
