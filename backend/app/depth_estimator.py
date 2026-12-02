import importlib.util
import threading
from collections.abc import Sequence
from typing import Any

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_QUALITY_SIZES = {
    "fast": 364,
    "balanced": 518,
    "high": 700,
}


class DepthEstimator:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Any = None
        self._processor: Any = None
        self._model_id: str | None = None
        self._device: Any = None
        self._device_name = "not loaded"

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def loaded_model_id(self) -> str | None:
        return self._model_id

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def dependencies_available(self) -> bool:
        return all(
            importlib.util.find_spec(module) is not None
            for module in ("torch", "transformers", "PIL", "numpy")
        )

    def load(self) -> str:
        model_id = DEPTH_MODEL_ID
        with self._lock:
            if self._model is not None and self._model_id == model_id:
                return self._device_name

            missing = [
                module
                for module in ("torch", "transformers", "PIL", "numpy")
                if importlib.util.find_spec(module) is None
            ]
            if missing:
                raise RuntimeError(
                    "Depth estimation dependencies are missing: "
                    + ", ".join(missing)
                    + ". Install backend/requirements.txt and restart the API."
                )

            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")

            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForDepthEstimation.from_pretrained(model_id)
            model.to(device)
            model.eval()

            old_model = self._model
            self._model = model
            self._processor = processor
            self._model_id = model_id
            self._device = device
            self._device_name = str(device)
            del old_model
            return self._device_name

    def estimate_batch(self, images: Sequence[Any], input_size: int) -> Any:
        import torch
        import torch.nn.functional as functional

        with self._lock:
            if self._model is None or self._processor is None:
                raise RuntimeError("The depth model has not been loaded.")
            image_size = (images[0].height, images[0].width)
            inputs = self._processor(
                images=list(images),
                return_tensors="pt",
                size={"height": input_size, "width": input_size},
            )
            inputs = {name: tensor.to(self._device) for name, tensor in inputs.items()}
            with torch.inference_mode():
                outputs = self._model(**inputs)
                depth = functional.interpolate(
                    outputs.predicted_depth.unsqueeze(1),
                    size=image_size,
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1)
            return depth.float().cpu().numpy()


estimator = DepthEstimator()
