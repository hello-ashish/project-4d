# FOURTH

FOURTH is a 4D video exploration workspace. It maps each decoded video frame's timestamp to W and can estimate per-frame relative depth to form an RGB XYZ-W point cloud.

## Frontend

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

The browser expects the depth API at `http://localhost:8000` by default. Override it with `NEXT_PUBLIC_DEPTH_API_URL` in `.env.local` if needed.

## Depth backend

Use Python 3.11–3.13 for the broadest current PyTorch wheel availability. The first AI processing run downloads the pretrained weights from Hugging Face and may take time; CPU-only inference works but can be slow. A CUDA or Apple MPS device is used automatically when available.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

The default model is [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), whose model card declares Apache-2.0. Depth Anything V2 outputs **relative** monocular depth, not physical measurements. No uploaded video is sent to Hugging Face; only the pretrained model weights are downloaded. The `fast`, `balanced`, and `high` quality options adjust model input resolution.

`FOURTH_FRONTEND_ORIGINS` can override the default CORS allow-list (localhost ports 3000 and 3001).

## Processing and limitations

- The backend decodes every source frame with OpenCV, runs depth inference in small batches, preserves each point's RGB, frame index, and timestamp, then packs XYZ-W data into typed arrays for the GPU renderer.
- Depth is normalized across the video with robust percentiles. Near/far range, intensity, and inversion configure scene-space relative depth; values are not meters.
- Point density adjusts per-frame resolution and the backend targets at most two million points.
- Surface mode connects neighboring pixels within each frame; frames are not connected across time.
- Uploads are limited to 250 MB and are stored temporarily until the result is downloaded.
- If depth estimation is disabled, the browser-only path intentionally produces a flat Z=0 temporal volume. If the backend/model fails, FOURTH reports the error and does not silently substitute that fallback.

## Test

```bash
npm test
npm run build
python -m unittest discover -s backend/tests
```

