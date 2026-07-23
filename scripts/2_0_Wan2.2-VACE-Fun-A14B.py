"""Step 2.0: Wan2.2 video generation with automatic captioning."""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

os.environ["DIFFSYNTH_DOWNLOAD_SOURCE"] = "huggingface"

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from diffsynth.models.wan_video_dit import get_wan_attention_backend_name
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import VideoData, save_video
from utils.args import create_base_parser, merge_args_with_config
from utils.seed import resolve_seed, set_global_seed
from utils.trajectory import format_arc_trajectory_name


def check_image_size(image_path, target_width=832, target_height=480):
    img = Image.open(image_path)
    width, height = img.size
    return width == target_width and height == target_height


def check_video_size(video_path, target_width=832, target_height=480):
    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return width == target_width and height == target_height


def build_vram_config(offload_mode: str):
    """Build DiffSynth ModelConfig VRAM residency settings.

    ``cpu`` keeps idle weights in host RAM (preferred on nodes with >=~100GB RAM).
    ``disk`` streams weights from SSD (safer when host RAM is tight).
    """
    mode = (offload_mode or "cpu").strip().lower()
    if mode not in {"cpu", "disk"}:
        raise ValueError(f"Unsupported stage_2.offload_mode={offload_mode!r}; use 'cpu' or 'disk'")

    if mode == "disk":
        offload_dtype, offload_device = "disk", "disk"
    else:
        offload_dtype, offload_device = torch.bfloat16, "cpu"

    return {
        "offload_dtype": offload_dtype,
        "offload_device": offload_device,
        "onload_dtype": torch.bfloat16,
        "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda:0",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda:0",
    }, mode


def generate_caption_from_video(video_path, device="cuda:0"):
    """Generate caption from video using Qwen3-VL-2B (all frames)."""
    try:
        from transformers import AutoProcessor
        from qwen_vl_utils import process_vision_info

        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        indices = np.linspace(0, total_frames - 1, total_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                frames.append(pil_image)
        cap.release()

        model_name = "Qwen/Qwen3-VL-2B-Instruct"
        from transformers import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name, dtype=torch.bfloat16, trust_remote_code=True
        ).to(device)
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

        if len(frames) == 1:
            vision_content = {"type": "image", "image": frames[0]}
        else:
            vision_content = {"type": "video", "video": frames, "fps": 1.0}

        messages = [{
            "role": "user",
            "content": [
                vision_content,
                {
                    "type": "text",
                    "text": "Given the input video, write ONE English caption for video generation. Describe the main subject identity and distinctive appearance (color/material/texture/unique marks), the scene/background, lighting and overall color tone, and the continuous action over time. Emphasize: photorealistic, natural lighting, consistent colors, stable textures, sharp details, smooth motion. Do NOT mention camera movement, shot type, lenses, viewpoint change, or any technical conditioning. Do NOT invent new objects. No uncertainty words. 40-80 words."
                }
            ]
        }]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        )
        inputs = inputs.to(device)

        generated_ids = model.generate(**inputs, max_new_tokens=400)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        caption = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        print(f"Generated caption: {caption}")

        del model
        del processor
        torch.cuda.empty_cache()
        return caption

    except ImportError as e:
        print(f"Warning: Cannot load Qwen3-VL model: {e}")
        print(f"Install: pip install transformers>=4.40.0 qwen-vl-utils")
        return "A scene with natural lighting and photorealistic details"
    except Exception as e:
        print(f"Warning: Caption generation failed: {e}")
        import traceback
        traceback.print_exc()
        return "A scene with natural lighting and photorealistic details"


def main():
    """Generate video using Wan2.2-VACE-Fun-A14B model."""
    parser = create_base_parser('Step 2.0: Wan2.2 video generation')
    parser.add_argument('--data_dir', type=str, required=False,
                        help='Data directory path')
    parser.add_argument('--trajectory_name', type=str, default=None,
                        help='Trajectory subdirectory name (e.g. arc_yaw_-120_scale_1p0)')
    parser.add_argument('--num_inference_steps', type=int, default=None, help='Inference steps')
    parser.add_argument('--sigma_shift', type=float, default=None, help='Noise shift')
    parser.add_argument('--cfg_scale', type=float, default=None, help='CFG guidance scale')
    parser.add_argument('--offload_mode', type=str, default=None, choices=['cpu', 'disk'],
                        help='VRAM offload mode: cpu (weights in RAM) or disk')
    parser.add_argument('--tea_cache_l1_thresh', type=float, default=None,
                        help='TeaCache L1 threshold; omit to use config default')
    parser.add_argument('--no-tea-cache', action='store_true',
                        help='Disable TeaCache even if config enables it')
    parser.add_argument('--tea_cache_model_id', type=str, default=None,
                        help='TeaCache coefficient table id')
    parser.add_argument('--tiled', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable VAE tiled encode/decode')
    parser.add_argument('--output', type=str, default=None, help='Output video path')
    parser.add_argument('--use_saved_prompt', action='store_true',
                        help='Use saved generated_prompt.txt instead of regenerating')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable deterministic PyTorch/CUDA settings')

    args = parser.parse_args()
    config = merge_args_with_config(args)
    timings = {}
    t_total0 = time.perf_counter()

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        rendering_dir = config.get('project.output_rendering_base')
        if not rendering_dir:
            raise ValueError("Must specify data directory via --data_dir or config project.output_rendering_base")
        rendering_path = Path(rendering_dir)
        if args.trajectory_name:
            trajectory_name = args.trajectory_name
        else:
            arc_type = config.get('stage_1.rendering.arc_type', 'yaw')
            arc_angle = config.get('stage_1.rendering.arc_angle', 90)
            arc_radius_scale = config.get('stage_1.rendering.arc_radius_scale', 1.0)
            trajectory_name = format_arc_trajectory_name(arc_type, arc_angle, arc_radius_scale)
        data_dir = rendering_path / trajectory_name

    seed = args.seed if args.seed is not None else resolve_seed(config, 'stage_2.seed', default=1)
    deterministic = args.deterministic if args.deterministic is not None else bool(config.get('common.deterministic', False))
    set_global_seed(seed, deterministic=deterministic)
    num_inference_steps = args.num_inference_steps if args.num_inference_steps is not None else config.get('stage_2.num_inference_steps', 36)
    sigma_shift = args.sigma_shift if args.sigma_shift is not None else config.get('stage_2.sigma_shift', 16.0)
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else config.get('stage_2.cfg_scale', 5.0)
    offload_mode = args.offload_mode if args.offload_mode is not None else config.get('stage_2.offload_mode', 'cpu')
    if args.no_tea_cache:
        tea_cache_l1_thresh = None
    elif args.tea_cache_l1_thresh is not None:
        tea_cache_l1_thresh = args.tea_cache_l1_thresh
    else:
        tea_cache_l1_thresh = config.get('stage_2.tea_cache_l1_thresh', None)
    tea_cache_model_id = (
        args.tea_cache_model_id
        if args.tea_cache_model_id is not None
        else config.get('stage_2.tea_cache_model_id', 'Wan2.2-VACE-Fun-A14B')
    )
    tiled = args.tiled if args.tiled is not None else bool(config.get('stage_2.tiled', True))

    attention_backend = get_wan_attention_backend_name()
    print(f"Wan DiT attention backend: {attention_backend}")
    if attention_backend == "sdpa":
        print(
            "Warning: falling back to PyTorch SDPA. Install flash-attn for ~1.1-1.3x DiT speedup:\n"
            "  bash scripts/install_flash_attn.sh"
        )
    elif attention_backend == "xformers":
        print(
            "Using xformers memory-efficient attention. "
            "Optional further speedup: bash scripts/install_flash_attn.sh"
        )

    reference_image_path = data_dir / "inference" / "reference_image.png"
    control_video_path = data_dir / "inference" / "rendered_depths.mp4"

    if not reference_image_path.exists():
        raise FileNotFoundError(f"Reference image not found: {reference_image_path}")
    if not control_video_path.exists():
        raise FileNotFoundError(f"Control video not found: {control_video_path}")

    image_ok = check_image_size(reference_image_path, target_width=832, target_height=480)
    video_ok = check_video_size(control_video_path, target_width=832, target_height=480)
    if not (image_ok and video_ok):
        raise ValueError("Image or video size mismatch (must be 832x480)")

    prompt_save_path = data_dir / "inference" / "generated_prompt.txt"
    if args.output is None:
        output_path = data_dir / "inference" / "output_video.mp4"
    else:
        output_path = Path(args.output)
    # Keep timing beside the video so parallel A/B jobs do not clobber each other.
    timing_path = output_path.with_name("stage2_timing.json")

    t0 = time.perf_counter()
    if args.use_saved_prompt and prompt_save_path.exists():
        with open(prompt_save_path, 'r', encoding='utf-8') as f:
            prompt = f.read().strip()
        print(f"Using saved prompt: {prompt}")
    else:
        if args.use_saved_prompt:
            print(f"Warning: --use_saved_prompt enabled but file not found: {prompt_save_path}")
        original_video_path = data_dir / "inference" / "original_images.mp4"
        if not original_video_path.exists():
            raise FileNotFoundError(f"Original video not found for caption generation: {original_video_path}")
        prompt = generate_caption_from_video(original_video_path, device="cuda:0")
        with open(prompt_save_path, 'w', encoding='utf-8') as f:
            f.write(prompt)
    timings["caption_s"] = round(time.perf_counter() - t0, 3)

    print(f"Loading Wan2.2 model (offload_mode={offload_mode})...")
    vram_config, offload_mode = build_vram_config(offload_mode)
    wan_ckpt = os.path.join(project_root, "checkpoints", "wan2.2")

    tokenizer_path = os.path.join(wan_ckpt, "tokenizer", "umt5-xxl")
    if not os.path.isdir(tokenizer_path):
        raise FileNotFoundError(
            f"Wan tokenizer not found: {tokenizer_path}\n"
            f"Run: bash download_checkpoints.sh wan"
        )

    t0 = time.perf_counter()
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda:0",
        redirect_common_files=False,
        model_configs=[
            ModelConfig(path=glob.glob(os.path.join(wan_ckpt, "high_noise_model", "diffusion_pytorch_model*.safetensors")), **vram_config),
            ModelConfig(path=glob.glob(os.path.join(wan_ckpt, "low_noise_model", "diffusion_pytorch_model*.safetensors")), **vram_config),
            ModelConfig(path=os.path.join(wan_ckpt, "models_t5_umt5-xxl-enc-bf16.pth"), **vram_config),
            ModelConfig(path=os.path.join(wan_ckpt, "Wan2.1_VAE.pth"), **vram_config),
        ],
        tokenizer_config=ModelConfig(path=tokenizer_path),
        vram_limit=torch.cuda.mem_get_info(0)[1] / (1024 ** 3) - 2,
    )
    timings["model_load_s"] = round(time.perf_counter() - t0, 3)

    print(
        f"Generating video: steps={num_inference_steps}, seed={seed}, "
        f"deterministic={deterministic}, sigma_shift={sigma_shift}, cfg_scale={cfg_scale}, "
        f"offload={offload_mode}, tiled={tiled}, "
        f"tea_cache_l1_thresh={tea_cache_l1_thresh}, tea_cache_model_id={tea_cache_model_id}, "
        f"attention={attention_backend}"
    )

    cap = cv2.VideoCapture(str(control_video_path))
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    control_video = VideoData(str(control_video_path), height=480, width=832)
    reference_image = Image.open(reference_image_path)

    negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走，五条腿，六条腿，脚不接触地面，抖动画面, 人有三只手，人有四只手"

    pipe_kwargs = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        vace_video=control_video,
        vace_reference_image=reference_image,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        seed=seed,
        sigma_shift=sigma_shift,
        cfg_scale=cfg_scale,
        tiled=tiled,
    )
    if tea_cache_l1_thresh is not None:
        pipe_kwargs["tea_cache_l1_thresh"] = float(tea_cache_l1_thresh)
        pipe_kwargs["tea_cache_model_id"] = str(tea_cache_model_id)

    # pipe() includes VACE encode + denoise loop + VAE decode.
    t0 = time.perf_counter()
    video = pipe(**pipe_kwargs)
    timings["denoise_and_vae_s"] = round(time.perf_counter() - t0, 3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    save_video(video, str(output_path), fps=15, quality=5)
    timings["save_video_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(time.perf_counter() - t_total0, 3)
    timings["settings"] = {
        "num_inference_steps": num_inference_steps,
        "sigma_shift": sigma_shift,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "deterministic": deterministic,
        "offload_mode": offload_mode,
        "tiled": tiled,
        "tea_cache_l1_thresh": tea_cache_l1_thresh,
        "tea_cache_model_id": tea_cache_model_id if tea_cache_l1_thresh is not None else None,
        "attention_backend": attention_backend,
        "num_frames": num_frames,
    }

    with open(timing_path, "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)
    print(f"Video saved to: {output_path}")
    print(f"Stage 2 timings (s): {json.dumps(timings, indent=2)}")
    print(f"Timing log: {timing_path}")


if __name__ == "__main__":
    main()
