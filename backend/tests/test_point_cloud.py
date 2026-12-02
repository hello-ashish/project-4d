import json
import struct
import unittest

import numpy as np

from backend.app.point_cloud import encode_point_cloud
from backend.app.video_processor import _normalize_depth_maps, _sample_dimensions


class PointCloudEncodingTests(unittest.TestCase):
    def test_binary_keeps_4d_coordinates_rgb_frame_index_and_timestamp(self) -> None:
        metadata = {
            "schemaVersion": 1,
            "frameCount": 1,
            "pointCount": 1,
            "sampleWidth": 1,
            "sampleHeight": 1,
            "sourceWidth": 1,
            "sourceHeight": 1,
            "duration": 1,
            "depthEnabled": True,
            "depthModel": "depth-anything/Depth-Anything-V2-Small-hf",
            "relativeDepth": True,
            "extractionMode": "opencv-source-frames",
        }
        payload = encode_point_cloud(
            metadata,
            np.asarray([[1, 2, 3, 0.5]], dtype=np.float32),
            np.asarray([[10, 20, 30]], dtype=np.uint8),
            np.asarray([7], dtype=np.uint32),
            np.asarray([0.75], dtype=np.float32),
        )

        header_length = struct.unpack_from("<I", payload)[0]
        header = json.loads(payload[4:4 + header_length])
        offset = (4 + header_length + 3) & ~3
        coordinates = struct.unpack_from("<4f", payload, offset)
        offset += 16
        self.assertEqual(payload[offset:offset + 3], bytes([10, 20, 30]))
        offset = (offset + 3 + 3) & ~3
        frame_index = struct.unpack_from("<I", payload, offset)[0]
        timestamp = struct.unpack_from("<f", payload, offset + 4)[0]

        self.assertEqual(header["depthEnabled"], True)
        self.assertEqual(header["extractionMode"], "opencv-source-frames")
        self.assertEqual(coordinates, (1.0, 2.0, 3.0, 0.5))
        self.assertEqual(frame_index, 7)
        self.assertAlmostEqual(timestamp, 0.75)

    def test_depth_normalization_maps_relative_values_to_requested_range(self) -> None:
        depth = np.arange(100, dtype=np.float32).reshape(10, 10)
        normal = _normalize_depth_maps([depth], near_depth=2, far_depth=-2, intensity=1, invert=False)[0]
        inverted = _normalize_depth_maps([depth], near_depth=2, far_depth=-2, intensity=1, invert=True)[0]

        self.assertAlmostEqual(float(normal[0, 0]), -2, places=5)
        self.assertAlmostEqual(float(normal[-1, -1]), 2, places=5)
        self.assertAlmostEqual(float(inverted[0, 0]), 2, places=5)
        self.assertAlmostEqual(float(inverted[-1, -1]), -2, places=5)

    def test_point_density_respects_the_estimated_memory_budget(self) -> None:
        width, height = _sample_dimensions(3840, 2160, 3000, "high")

        self.assertLessEqual(width * height * 3000, 2_000_000)
        self.assertGreater(width, 2)
        self.assertGreater(height, 2)


if __name__ == "__main__":
    unittest.main()
