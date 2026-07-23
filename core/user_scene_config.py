"""YAML templates for mask-UI user scenes."""

DEFAULT_ARC_TYPE = 'yaw'
DEFAULT_ARC_ANGLE = -120
DEFAULT_ARC_RADIUS_SCALE = 1.0
DEFAULT_NUM_KEYFRAMES = 8


def build_user_scene_config_yaml(
    scene_name: str,
    *,
    human_only: bool,
    arc_type: str = DEFAULT_ARC_TYPE,
    arc_angle: int = DEFAULT_ARC_ANGLE,
    arc_radius_scale: float = DEFAULT_ARC_RADIUS_SCALE,
    num_keyframes: int = DEFAULT_NUM_KEYFRAMES,
) -> str:
    """Return YAML for configs/scenes/{scene}.yaml (object or human-only SMPL-X)."""
    if human_only:
        return f"""# Human-only SMPL-X scene (direct Stage 0 prep; no SV4D / VGGT canonical).
_base_: ../default.yaml

project:
  name: {scene_name}
  input_images: data/{scene_name}/images
  input_masks: data/{scene_name}/masks
  output_root: outputs

common:
  seed: 88

stage_0:
  preparation:
    mode: direct

stage_1:
  smplx:
    enabled: true
    pipeline_mode: human_only
    export_meshes: true
    shared_beta_method: median
    refine_poses: true
    allow_partial_fits: true
    use_joint_anchors: false
    overlay_on_pointcloud: false
    render_depth_normals: false
    align:
      source: cam
      joint_source: vitpose
      temporal:
        enabled: false
      dense_align: false
  camera:
    mode: arc
    arc_type: {arc_type}
    arc_angle: {arc_angle}
    num_keyframes: {num_keyframes}

  rendering:
    arc_type: {arc_type}
    arc_angle: {arc_angle}
    arc_radius_scale: {arc_radius_scale}
    foreground_source: smplx_proxy
    use_trajectory_ground: false
"""
    return f"""_base_: ../default.yaml

project:
  name: {scene_name}
  input_images: data/{scene_name}/images
  input_masks: data/{scene_name}/masks
  output_root: outputs

# Camera trajectory — customize for your scene.
# arc_type: yaw (horizontal orbit) | pitch (vertical tilt) | roll (lateral roll)
# arc_angle: signed degrees (e.g. -120 for left orbit, +90 for right)
# arc_radius_scale: 1.0 = scene-fit radius; <1 closer, >1 farther
stage_1:
  camera:
    mode: arc
    arc_type: {arc_type}
    arc_angle: {arc_angle}
    num_keyframes: {num_keyframes}

  rendering:
    arc_type: {arc_type}
    arc_angle: {arc_angle}
    arc_radius_scale: {arc_radius_scale}
"""
