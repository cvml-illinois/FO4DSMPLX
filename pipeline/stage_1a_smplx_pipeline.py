"""Stage 1A SMPL-X human pipeline: estimation, monocular DPG lift, joint alignment.

Skips VGGT foreground reconstruction and the legacy VGGT↔DPG align step.
"""

from pathlib import Path
from typing import Optional

from utils.config import Config
from utils.logging import setup_logger
from core.pointcloud import BackgroundPointCloudGenerator
from core.smplx_alignment import SMPLXMeshAligner
from core.smplx_export import ensure_smplx_visualizations, format_export_summary, smplx_visualizations_complete
from core.smplx_proxy import SmplxProxyBuilder
from core.smplx_sequence_backend import backend_display_name, create_smplx_backend, get_smplx_backend_name
from core.stage_1a_artifacts import (
    count_smplx_outputs,
    recommend_smplx_resume_from,
    require_human_only_preparation,
    smplx_backend_mismatch,
    smplx_outputs_any,
    smplx_outputs_complete,
    smplx_proxy_density_requirements,
    smplx_proxy_outputs_complete,
    smplx_world_outputs_complete,
)

logger = setup_logger('stage_1a_smplx')


class Stage1ASmplxPipeline:
    """Stage 1A for human scenes: SMPL-X + monocular lift + Sim(3) alignment."""

    STEPS = ['smplx', 'monocular', 'smplx_align', 'build_proxy']

    def __init__(self, config: Config):
        self.config = config
        self.data_dir = Path(config.get('project.output_prepared'))

    def run(self, resume_from: Optional[str] = None):
        logger.info('=' * 60)
        logger.info('Stage 1A (SMPL-X human): smplx -> monocular -> smplx_align -> build_proxy')
        logger.info('=' * 60)
        logger.info(f'Data directory: {self.data_dir}')
        logger.info('Skipping: VGGT foreground, SV4D multiview, legacy align')
        logger.info('=' * 60)

        num_frames = self.config.get('common.num_frames')
        require_human_only_preparation(self.data_dir, num_frames)
        effective_resume = recommend_smplx_resume_from(self.data_dir, num_frames, resume_from)
        if effective_resume != resume_from:
            if resume_from:
                logger.warning(
                    f"Adjusting resume_from '{resume_from}' -> '{effective_resume}' "
                    f'(required SMPL-X artifacts missing on disk)'
                )
            else:
                logger.info(f"Auto-resuming from step '{effective_resume}'")
            resume_from = effective_resume

        start_idx = self._get_start_index(resume_from)
        if resume_from:
            logger.info(f"\n-> Resuming from step '{resume_from}'\n")

        for i in range(start_idx, len(self.STEPS)):
            step_name = self.STEPS[i]
            logger.info(f"\n{'=' * 60}")
            logger.info(f'Step {i + 1}/{len(self.STEPS)}: {step_name}')
            logger.info(f"{'=' * 60}")

            try:
                step_method = getattr(self, f'_run_{step_name}')
                step_method()
                logger.info(f'✅ {step_name} completed\n')
            except Exception as exc:
                logger.error(f'❌ {step_name} failed: {exc}')
                logger.info(f'💡 After fixing it, resume with: --resume_from {step_name}')
                raise

        logger.info('=' * 60)
        logger.info('🎉 Stage 1A (SMPL-X human) completed.')
        logger.info('=' * 60)

    def _run_smplx(self):
        if not self.config.get('stage_1.smplx.enabled', False):
            raise RuntimeError(
                'SMPL-X human pipeline requires stage_1.smplx.enabled=true'
            )

        num_frames = self.config.get('common.num_frames')
        export_meshes = self.config.get('stage_1.smplx.export_meshes', True)
        backend_name = get_smplx_backend_name(self.config)
        estimator = create_smplx_backend(self.config)
        present, total, _ = count_smplx_outputs(self.data_dir, num_frames)

        mismatched = smplx_backend_mismatch(self.data_dir, backend_name, num_frames)
        if mismatched and not self.config.get('stage_1.smplx.force_reinfer', False):
            logger.warning(
                f'On-disk SMPL-X fits were produced by a different backend '
                f'({len(mismatched)} frame(s)). Set stage_1.smplx.force_reinfer=true '
                f'or run cleanup before switching backends.'
            )

        if (
            smplx_outputs_complete(self.data_dir, num_frames)
            and not mismatched
            and not self.config.get('stage_1.smplx.force_reinfer', False)
        ):
            logger.info('SMPL-X outputs already present for all frames; skipping inference')
            if export_meshes and not smplx_visualizations_complete(self.data_dir, num_frames):
                logger.info('Exporting missing SMPL-X mesh visualizations')
                stats = ensure_smplx_visualizations(
                    str(self.data_dir),
                    estimator,
                    num_frames=num_frames,
                    export_meshes=True,
                )
                if stats:
                    logger.info(format_export_summary(stats))
            return

        if present > 0 and not self.config.get('stage_1.smplx.force_reinfer', False):
            logger.info(
                f'Partial SMPL-X fits on disk ({present}/{total}); '
                f'skipping re-inference (set stage_1.smplx.force_reinfer=true to redo)'
            )
            if export_meshes:
                stats = ensure_smplx_visualizations(
                    str(self.data_dir),
                    estimator,
                    num_frames=num_frames,
                    export_meshes=True,
                )
                if stats:
                    logger.info(format_export_summary(stats))
            return

        logger.info(f'Using {backend_display_name(self.config)} (backend={backend_name})')
        process_kwargs = dict(
            data_dir=str(self.data_dir),
            num_frames=num_frames,
            allow_partial_fits=self.config.get('stage_1.smplx.allow_partial_fits', False),
        )
        estimator.process_all_frames(**process_kwargs)

    def _run_monocular(self):
        """Monocular DPG lift: partial FG pointmaps + global_camera.json."""
        logger.info('Using BackgroundPointCloudGenerator (monocular lift only)')
        generator = BackgroundPointCloudGenerator.from_config(self.config)
        generator.load_model()
        generator.generate_global_background(
            data_dir=str(self.data_dir),
            num_frames=self.config.get('common.num_frames'),
        )

    def _run_smplx_align(self):
        num_frames = self.config.get('common.num_frames')
        if smplx_world_outputs_complete(self.data_dir, num_frames):
            logger.info('SMPL-X world meshes already present for all fitted frames; skipping')
            return

        logger.info('Using SMPLXMeshAligner (joint RANSAC Umeyama)')
        aligner = SMPLXMeshAligner.from_config(self.config)
        aligner.align_all_frames(
            data_dir=str(self.data_dir),
            num_frames=num_frames,
        )

    def _run_build_proxy(self):
        num_frames = self.config.get('common.num_frames')
        require_dense, min_surface = smplx_proxy_density_requirements(self.config)
        if smplx_proxy_outputs_complete(
            self.data_dir, num_frames,
            require_dense=require_dense, min_surface_samples=min_surface,
        ):
            logger.info('SMPL-X FG proxy already built for all fitted frames; skipping')
            return

        logger.info('Using SmplxProxyBuilder (dense SMPL-X surface proxy replaces partial FG)')
        builder = SmplxProxyBuilder.from_config(self.config)
        builder.build_all_frames(
            data_dir=str(self.data_dir),
            num_frames=num_frames,
        )

    def _get_start_index(self, resume_from: Optional[str]) -> int:
        if resume_from is None:
            return 0
        if resume_from not in self.STEPS:
            raise ValueError(
                f"Invalid step name: {resume_from}\n"
                f"Choices: {', '.join(self.STEPS)}"
            )
        return self.STEPS.index(resume_from)
