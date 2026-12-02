from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .depth_estimator import DEPTH_MODEL_ID, DEPTH_QUALITY_SIZES, estimator
from .point_cloud import encode_point_cloud

DEPTH_BATCH_SIZE = 4
MAX_POINTS = 2_000_000
BASE_DENSITIES = {"low": 32, "medium": 48, "high": 72}


def _sample_dimensions(width: int, height: int, frame_count: int, density: str) -> tuple[int, int]:
    aspect = width / height
    max_side = BASE_DENSITIES[density]
    target_width = max_side if aspect >= 1 else max(2, round(max_side * aspect))
    target_height = max(2, round(max_side / aspect)) if aspect >= 1 else max_side
    point_limit_per_frame = max(4, MAX_POINTS // max(frame_count, 1))
    scale = min(1.0, (point_limit_per_frame / (target_width * target_height)) ** 0.5)
    return max(2, round(target_width * scale)), max(2, round(target_height * scale))


def _normalize_depth_maps(
    depth_maps: list[np.ndarray],
    near_depth: float,
    far_depth: float,
    intensity: float,
    invert: bool,
) -> list[np.ndarray]:
    flattened = np.concatenate([depth.reshape(-1) for depth in depth_maps])
    if not np.isfinite(flattened).all():
        raise RuntimeError("The depth model returned non-finite depth values.")
    low, high = np.percentile(flattened, [2, 98])
    if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-8:
        normalized = [np.full(depth.shape, 0.5, dtype=np.float32) for depth in depth_maps]
    else:
        normalized = [
            np.clip((depth - low) / (high - low), 0, 1).astype(np.float32)
            for depth in depth_maps
        ]
    midpoint = (near_depth + far_depth) / 2
    half_range = (near_depth - far_depth) / 2
    return [
        (midpoint + ((1 - depth if invert else depth) - 0.5) * 2 * half_range * intensity).astype(np.float32)
        for depth in normalized
    ]


def process_video(
    input_path: Path,
    result_path: Path,
    settings: dict[str, Any],
    progress: Callable[[str, int], None],
) -> None:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError("The video decoder could not open this file or codec.")
    try:
        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if source_width <= 0 or source_height <= 0:
            raise RuntimeError("Could not read the video's dimensions.")
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        duration = expected_frames / fps if expected_frames > 0 else 0.0
        if duration <= 0:
            raise RuntimeError("Could not determine the video duration.")
        sample_width, sample_height = _sample_dimensions(
            source_width,
            source_height,
            expected_frames,
            settings["point_density"],
        )
        progress("extracting_frames", 1)
        progress("loading_depth_model", 2)
        estimator.load()
        progress("estimating_depth", 3)

        frame_times: list[float] = []
        colors: list[np.ndarray] = []
        raw_depth_maps: list[np.ndarray] = []
        batch_images: list[Image.Image] = []
        batch_colors: list[np.ndarray] = []
        batch_times: list[float] = []
        frame_index = 0
        previous_timestamp = -1.0

        def estimate_pending_batch() -> None:
            if not batch_images:
                return
            input_size = DEPTH_QUALITY_SIZES[settings["quality"]]
            batch_limit = 1 if settings["quality"] == "high" else DEPTH_BATCH_SIZE
            depth_batch = estimator.estimate_batch(batch_images[:batch_limit], input_size)
            for depth_map, rgb, timestamp in zip(
                depth_batch,
                batch_colors[:batch_limit],
                batch_times[:batch_limit],
                strict=True,
            ):
                raw_depth_maps.append(depth_map.astype(np.float32, copy=False))
                colors.append(rgb)
                frame_times.append(timestamp)
            del batch_images[:batch_limit]
            del batch_colors[:batch_limit]
            del batch_times[:batch_limit]

        while True:
            success, bgr_frame = capture.read()
            if not success:
                break
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            timestamp = timestamp_ms / 1000 if timestamp_ms > 0 else frame_index / fps
            timestamp = max(previous_timestamp, min(duration, timestamp))
            previous_timestamp = timestamp
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(
                rgb_frame,
                (sample_width, sample_height),
                interpolation=cv2.INTER_AREA,
            )
            batch_images.append(Image.fromarray(resized))
            batch_colors.append(resized)
            batch_times.append(timestamp)
            frame_index += 1
            batch_limit = 1 if settings["quality"] == "high" else DEPTH_BATCH_SIZE
            if len(batch_images) >= batch_limit:
                estimate_pending_batch()
                if expected_frames > 0:
                    progress("estimating_depth", min(80, 5 + int(75 * frame_index / expected_frames)))

        estimate_pending_batch()
        capture.release()
        if not raw_depth_maps:
            raise RuntimeError("No decodable video frames were found.")

        actual_duration = max(duration, frame_times[-1] if frame_times else 0.0)
        progress("generating_3d_geometry", 84)
        z_maps = _normalize_depth_maps(
            raw_depth_maps,
            settings["near_depth"],
            settings["far_depth"],
            settings["depth_intensity"],
            settings["invert_depth"],
        )
        frame_count = len(frame_times)
        pixels_per_frame = sample_width * sample_height
        point_count = frame_count * pixels_per_frame
        coordinates = np.empty((frame_count, sample_height, sample_width, 4), dtype="<f4")
        x_values = np.linspace(-source_width / source_height, source_width / source_height, sample_width, dtype=np.float32)
        y_values = np.linspace(1, -1, sample_height, dtype=np.float32)
        progress("mapping_time_to_w", 88)
        for frame_number, (z_map, timestamp) in enumerate(zip(z_maps, frame_times, strict=True)):
            coordinates[frame_number, :, :, 0] = x_values[None, :]
            coordinates[frame_number, :, :, 1] = y_values[:, None]
            coordinates[frame_number, :, :, 2] = z_map
            coordinates[frame_number, :, :, 3] = (timestamp / actual_duration) * 2 - 1

        progress("constructing_4d_volume", 94)
        all_colors = np.stack(colors).astype(np.uint8, copy=False).reshape(point_count, 3)
        frame_indices = np.repeat(np.arange(frame_count, dtype="<u4"), pixels_per_frame)
        all_coordinates = coordinates.reshape(point_count, 4)
        metadata = {
            "schemaVersion": 1,
            "frameCount": frame_count,
            "pointCount": point_count,
            "sampleWidth": sample_width,
            "sampleHeight": sample_height,
            "sourceWidth": source_width,
            "sourceHeight": source_height,
            "duration": actual_duration,
            "fps": fps,
            "depthEnabled": True,
            "depthModel": DEPTH_MODEL_ID,
            "modelInputSize": DEPTH_QUALITY_SIZES[settings["quality"]],
            "relativeDepth": True,
            "depthRange": [settings["far_depth"], settings["near_depth"]],
            "depthIntensity": settings["depth_intensity"],
            "depthInverted": settings["invert_depth"],
            "frameExtraction": "opencv-decoded source frames",
            "extractionMode": "opencv-source-frames",
        }
        result = encode_point_cloud(metadata, all_coordinates, all_colors, frame_indices, np.asarray(frame_times, dtype="<f4"))
        result_path.write_bytes(result)
        progress("rendering_completed_scene", 100)
    finally:
        capture.release()
