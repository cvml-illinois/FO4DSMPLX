"""Stage 1 SMPL-X finish: geometry-complete proxy, rendering, and video generation."""

from pathlib import Path
from typing import Optional

from utils.config import Config
from utils.logging import setup_logger
from core.smplx_proxy import SmplxProxyBuilder
from core.stage_1a_artifacts import smplx_proxy_density_requirements, smplx_proxy_outputs_complete
from pipeline.stage_1b_rendering_pipeline import Stage1BRenderingPipeline
from pipeline.stage_2_pipeline import Stage2VideoPipeline

logger = setup_logger('stage_1_smplx_finish')


class Stage1SmplxFinishPipeline:
    """Build SMPL-X FG proxy, render orbit depths, and run Stage 2 video."""

    STEPS = ['build_proxy', 'render', 'video']

    def __init__(self, config: Config):
        self.config = config
        self.config.update('stage_1.smplx.enabled', True)
        if self.config.get('stage_1.smplx.pipeline_mode', 'default') != 'human_only':
            self.config.update('stage_1.smplx.pipeline_mode', 'human_only')
        if self.config.get('stage_1.rendering.foreground_source', 'auto') == 'auto':
            self.config.update('stage_1.rendering.foreground_source', 'smplx_proxy')
        self.config.update('stage_1.smplx.render_depth_normals', False)
        self.data_dir = self.config.get('project.output_prepared')

    def run(self,
            resume_from: Optional[str] = None,
            trajectory_json: Optional[str] = None,
            trajectory_name: Optional[str] = None):
        logger.info('=' * 60)
        logger.info('Stage 1 SMPL-X finish: build_proxy -> render -> video')
        logger.info('=' * 60)
        logger.info(f'Prepared data: {self.data_dir}')
        logger.info('=' * 60)

        if not trajectory_name and trajectory_json:
            trajectory_name = Path(trajectory_json).stem
            logger.info(f"Derived trajectory name from trajectory_json: {trajectory_name}")

        start_idx = 0 if resume_from is None else self.STEPS.index(resume_from)
        if resume_from:
            logger.info(f"Resuming from '{resume_from}'")

        for i in range(start_idx, len(self.STEPS)):
            step = self.STEPS[i]
            logger.info(f"\n{'=' * 60}\nStep {i + 1}/{len(self.STEPS)}: {step}\n{'=' * 60}")
            try:
                getattr(self, f'_run_{step}')(trajectory_json=trajectory_json, trajectory_name=trajectory_name)
                logger.info(f'✅ {step} completed')
            except Exception as exc:
                logger.error(f'❌ {step} failed: {exc}')
                logger.info(f'💡 Resume with: --resume_from {step}')
                raise

        logger.info('=' * 60)
        logger.info('🎉 SMPL-X finish pipeline completed.')
        logger.info('=' * 60)

    def _run_build_proxy(self, **_kwargs):
        num_frames = self.config.get('common.num_frames')
        require_dense, min_surface = smplx_proxy_density_requirements(self.config)
        if smplx_proxy_outputs_complete(
            self.data_dir, num_frames,
            require_dense=require_dense, min_surface_samples=min_surface,
        ):
            logger.info('SMPL-X FG proxy already complete; skipping')
            return
        builder = SmplxProxyBuilder.from_config(self.config)
        builder.build_all_frames(str(self.data_dir), num_frames=num_frames)

    def _run_render(self, trajectory_json: Optional[str] = None, trajectory_name: Optional[str] = None, **_kwargs):
        Stage1BRenderingPipeline(self.config).run(
            trajectory_json=trajectory_json,
            trajectory_name=trajectory_name,
        )

    def _run_video(self, trajectory_name: Optional[str] = None, **_kwargs):
        Stage2VideoPipeline(self.config).run(trajectory_name=trajectory_name)
