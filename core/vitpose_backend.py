"""Official ViTPose top-down inference wrapper for Stage 1A alignment."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from core.smplx_paths import resolve_path

DEFAULT_VITPOSE_REPO_ROOT = Path(__file__).resolve().parent.parent / 'third_party' / 'ViTPose'
DEFAULT_VITPOSE_CONFIG = (
    'configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/'
    'ViTPose_huge_coco_256x192.py'
)
DEFAULT_VITPOSE_CHECKPOINT = (
    Path(__file__).resolve().parent.parent / 'checkpoints' / 'vitpose' / 'coco.pth'
)


VITPOSE_COCO_17_NAMES = [
    'Nose',
    'L_Eye',
    'R_Eye',
    'L_Ear',
    'R_Ear',
    'L_Shoulder',
    'R_Shoulder',
    'L_Elbow',
    'R_Elbow',
    'L_Wrist',
    'R_Wrist',
    'L_Hip',
    'R_Hip',
    'L_Knee',
    'R_Knee',
    'L_Ankle',
    'R_Ankle',
]


def _resolve_maybe_repo_relative(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    repo_candidate = (repo_root / path).resolve()
    if repo_candidate.exists():
        return repo_candidate
    return resolve_path(path)


@dataclass
class ViTPoseDetection:
    """Single-person top-down keypoint result in image coordinates."""

    keypoints_xy: np.ndarray
    keypoint_scores: np.ndarray
    keypoint_names: np.ndarray
    bbox_xywh: np.ndarray
    bbox_source: str
    config_path: Path
    checkpoint_path: Path


class ViTPoseBackend:
    """Thin wrapper around the vendored official ViTPose repo."""

    def __init__(
        self,
        repo_root: str | Path = DEFAULT_VITPOSE_REPO_ROOT,
        config_path: str | Path = DEFAULT_VITPOSE_CONFIG,
        checkpoint_path: str | Path = DEFAULT_VITPOSE_CHECKPOINT,
        *,
        device: str = 'cuda:0',
        bbox_source: str = 'processed',
    ):
        self.repo_root = resolve_path(repo_root)
        self.config_path = _resolve_maybe_repo_relative(config_path, self.repo_root)
        self.checkpoint_path = _resolve_maybe_repo_relative(checkpoint_path, self.repo_root)
        self.device = str(device)
        self.bbox_source = str(bbox_source).lower()

        self._pose_model = None
        self._dataset_info = None
        self._inference_fn = None

    @classmethod
    def from_config(cls, config) -> 'ViTPoseBackend':
        from utils.config import Config

        if not isinstance(config, Config):
            config = Config(config)
        return cls(
            repo_root=config.get('stage_1.smplx.align.vitpose.repo_root', DEFAULT_VITPOSE_REPO_ROOT),
            config_path=config.get('stage_1.smplx.align.vitpose.config_path', DEFAULT_VITPOSE_CONFIG),
            checkpoint_path=config.get(
                'stage_1.smplx.align.vitpose.checkpoint_path',
                DEFAULT_VITPOSE_CHECKPOINT,
            ),
            device=config.get('stage_1.smplx.align.vitpose.device', config.get('common.device', 'cuda:0')),
            bbox_source=config.get('stage_1.smplx.align.vitpose.bbox_source', 'processed'),
        )

    @contextmanager
    def _repo_import_context(self) -> Iterator[None]:
        import sys

        additions = [
            str(self.repo_root),
            str((self.repo_root / 'mmcv_custom').resolve()),
        ]
        inserted = []
        for entry in reversed(additions):
            if entry not in sys.path:
                sys.path.insert(0, entry)
                inserted.append(entry)
        try:
            yield
        finally:
            for entry in inserted:
                try:
                    sys.path.remove(entry)
                except ValueError:
                    pass

    def _lazy_init(self) -> None:
        if self._pose_model is not None:
            return

        if not self.repo_root.is_dir():
            raise FileNotFoundError(
                f'ViTPose repo not found: {self.repo_root}. '
                'Vendor the official repo under third_party/ViTPose.'
            )
        if not self.config_path.is_file():
            raise FileNotFoundError(f'ViTPose config not found: {self.config_path}')
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f'ViTPose checkpoint not found: {self.checkpoint_path}. '
                'Download the official ViTPose++ checkpoint and run '
                '`python tools/model_split.py --source <checkpoint>` inside the vendored repo '
                'before using this backend.'
            )

        with self._repo_import_context():
            try:
                from mmpose.apis import inference_top_down_pose_model, init_pose_model
                from mmpose.datasets import DatasetInfo
            except Exception as exc:  # pragma: no cover - importability depends on local environment
                raise ImportError(
                    'Failed to import the vendored ViTPose stack. Ensure the official ViTPose '
                    'dependencies are installed (mmcv/mmpose stack from the repo README).\n'
                    f'  Underlying error: {type(exc).__name__}: {exc}\n'
                    '  Fix (in freeorbit4dtest): bash scripts/install_vitpose_deps.sh'
                ) from exc

            self._pose_model = init_pose_model(
                str(self.config_path),
                str(self.checkpoint_path),
                device=self.device,
            )
            dataset_info = self._pose_model.cfg.data['test'].get('dataset_info', None)
            self._dataset_info = DatasetInfo(dataset_info) if dataset_info is not None else None
            self._inference_fn = inference_top_down_pose_model

    def ensure_ready(self) -> 'ViTPoseBackend':
        """Validate repo/config/checkpoint/importability and initialize the model."""
        self._lazy_init()
        return self

    def infer(self, image_path: str | Path, bbox_xywh: np.ndarray) -> ViTPoseDetection:
        """Run single-person top-down pose estimation for one frame."""
        self._lazy_init()
        assert self._inference_fn is not None

        image_path = str(resolve_path(image_path))
        bbox_xywh = np.asarray(bbox_xywh, dtype=np.float32).reshape(4)
        person_results = [{'bbox': bbox_xywh.tolist()}]
        with self._repo_import_context():
            pose_results, _ = self._inference_fn(
                self._pose_model,
                image_path,
                person_results,
                format='xywh',
                dataset_info=self._dataset_info,
            )

        if not pose_results:
            raise RuntimeError(f'ViTPose returned no pose result for image: {image_path}')

        if len(pose_results) > 1:
            pose_result = max(
                pose_results,
                key=lambda item: float(np.asarray(item['keypoints'])[:, 2].mean()),
            )
        else:
            pose_result = pose_results[0]

        keypoints = np.asarray(pose_result['keypoints'], dtype=np.float32)
        if keypoints.ndim != 2 or keypoints.shape[0] != 17 or keypoints.shape[1] < 3:
            raise ValueError(
                'Expected ViTPose body keypoints shaped (17, >=3); '
                f'got {keypoints.shape} from {self.config_path.name}'
            )

        return ViTPoseDetection(
            keypoints_xy=keypoints[:, :2].astype(np.float32),
            keypoint_scores=keypoints[:, 2].astype(np.float32),
            keypoint_names=np.asarray(VITPOSE_COCO_17_NAMES, dtype=object),
            bbox_xywh=bbox_xywh.astype(np.float32),
            bbox_source=self.bbox_source,
            config_path=self.config_path,
            checkpoint_path=self.checkpoint_path,
        )
