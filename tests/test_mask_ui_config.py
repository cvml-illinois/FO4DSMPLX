"""Tests for mask UI generated user configs."""

import unittest

from core.user_scene_config import build_user_scene_config_yaml


class MaskUiConfigTest(unittest.TestCase):
    def test_human_only_config_includes_smplx_direct_prep(self):
        yaml_text = build_user_scene_config_yaml('kick', human_only=True)
        self.assertIn('pipeline_mode: human_only', yaml_text)
        self.assertIn('mode: direct', yaml_text)
        self.assertIn('foreground_source: smplx_proxy', yaml_text)
        self.assertIn('input_images: data/kick/images', yaml_text)
        self.assertIn('output_root: outputs', yaml_text)
        self.assertNotIn('data/user/', yaml_text)
        self.assertNotIn('outputs/user', yaml_text)
        self.assertIn('joint_source: vitpose', yaml_text)
        self.assertIn('temporal:\n        enabled: false', yaml_text)
        self.assertIn('dense_align: false', yaml_text)

    def test_object_config_omits_smplx(self):
        yaml_text = build_user_scene_config_yaml('camel', human_only=False)
        self.assertNotIn('pipeline_mode: human_only', yaml_text)
        self.assertIn('input_images: data/camel/images', yaml_text)
        self.assertIn('output_root: outputs', yaml_text)
        self.assertNotIn('data/user/', yaml_text)


if __name__ == '__main__':
    unittest.main()
