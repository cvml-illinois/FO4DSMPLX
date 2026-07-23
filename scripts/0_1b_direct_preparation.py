#!/usr/bin/env python3
"""Direct scene preparation from raw images/masks (no SV4D multiview)."""

import os
import sys
import argparse

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.data_processor import DataProcessor
from utils.args import create_base_parser, merge_args_with_config


def create_parser():
    parser = create_base_parser('Step 0.1b: direct preparation (SMPL-X human path)')
    parser.add_argument('--images_dir', type=str, help='Raw images directory')
    parser.add_argument('--masks_dir', type=str, help='Foreground masks directory')
    parser.add_argument('--output_dir', type=str, help='Prepared output directory')
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    config = merge_args_with_config(args)

    images_dir = args.images_dir or config.get('project.input_images')
    masks_dir = args.masks_dir or config.get('project.input_masks')
    output_dir = args.output_dir or config.get('project.output_prepared')

    if not images_dir or not masks_dir or not output_dir:
        raise ValueError(
            'Must specify --images_dir, --masks_dir, and --output_dir '
            'or set project.input_images, project.input_masks, project.output_prepared'
        )

    processor = DataProcessor.from_config(config)
    processor.process_scene_from_raw(
        images_dir=images_dir,
        masks_dir=masks_dir,
        output_dir=output_dir,
        num_frames=config.get('common.num_frames'),
    )


if __name__ == '__main__':
    main()
