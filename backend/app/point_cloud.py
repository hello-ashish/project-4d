import json
import struct
from typing import Any

import numpy as np


def _align4(data: bytearray) -> None:
    data.extend(b"\0" * ((-len(data)) % 4))


def encode_point_cloud(
    metadata: dict[str, Any],
    coordinates: np.ndarray,
    colors: np.ndarray,
    frame_indices: np.ndarray,
    frame_times: np.ndarray,
) -> bytes:
    coordinates_bytes = np.asarray(coordinates, dtype="<f4").tobytes(order="C")
    colors_bytes = np.asarray(colors, dtype="u1").tobytes(order="C")
    frame_indices_bytes = np.asarray(frame_indices, dtype="<u4").tobytes(order="C")
    frame_times_bytes = np.asarray(frame_times, dtype="<f4").tobytes(order="C")
    header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    output = bytearray(struct.pack("<I", len(header)))
    output.extend(header)
    _align4(output)
    output.extend(coordinates_bytes)
    output.extend(colors_bytes)
    _align4(output)
    output.extend(frame_indices_bytes)
    output.extend(frame_times_bytes)
    return bytes(output)
