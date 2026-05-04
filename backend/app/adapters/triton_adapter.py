"""
TritonAdapter — routes inference requests to NVIDIA Triton Inference Server
via its HTTP REST API (tritonclient.http).

The Triton server runs inside Docker on port 8900 (host-side).
Endpoint: POST http://localhost:8900/v2/models/plant_disease/infer
"""

import numpy as np
import logging
from typing import Optional
from .base import BaseModelAdapter

logger = logging.getLogger(__name__)


class TritonAdapter(BaseModelAdapter):
    """Adapter that routes predictions through Triton Inference Server."""

    def __init__(
        self,
        model_name: str = "plant_disease",
        triton_url: str = "localhost:8900",
        model_version: str = "1",
        labels_path: str = None,
    ):
        # BaseModelAdapter expects a model_path — pass a placeholder
        super().__init__(model_path=triton_url, labels_path=labels_path)
        self.model_name    = model_name
        self.triton_url    = triton_url          # e.g. "localhost:8900"
        self.model_version = model_version
        self.model_type    = "triton"
        self._client: Optional[object] = None   # tritonclient.http.InferenceServerClient

    # ─────────────────────────────────────────────────────────────────────────
    def load_model(self, model_path: str = None, model_config: dict = None) -> bool:
        """Connect to Triton and verify the model is ready."""
        try:
            import tritonclient.http as httpclient

            self._client = httpclient.InferenceServerClient(
                url=self.triton_url, verbose=False
            )

            # Server health
            if not self._client.is_server_live():
                raise ConnectionError(f"Triton server at {self.triton_url} is not live")
            if not self._client.is_server_ready():
                raise ConnectionError(f"Triton server at {self.triton_url} is not ready")

            # Model readiness
            if not self._client.is_model_ready(self.model_name, self.model_version):
                raise ConnectionError(
                    f"Model '{self.model_name}' v{self.model_version} is not ready on Triton"
                )

            # Load labels from config
            self.labels = self.load_labels()

            logger.info(
                f"[TritonAdapter] Connected to Triton at {self.triton_url}  "
                f"model={self.model_name}  classes={len(self.labels)}"
            )
            print(f"[TritonAdapter] Triton connection OK — {self.model_name} v{self.model_version}")
            return True

        except ImportError:
            logger.error("[TritonAdapter] tritonclient is not installed. Run: pip install tritonclient[http]")
            raise
        except Exception as exc:
            logger.error(f"[TritonAdapter] Failed to connect to Triton: {exc}")
            raise

    # ─────────────────────────────────────────────────────────────────────────
    def preprocess_image(self, image) -> np.ndarray:
        """Resize to 224×224, normalise to [0, 1], shape=(1,224,224,3)."""
        image = image.resize((224, 224))
        if image.mode != "RGB":
            image = image.convert("RGB")
        arr = np.array(image, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)          # (1, 224, 224, 3)

    # ─────────────────────────────────────────────────────────────────────────
    def predict(self, image_array: np.ndarray) -> np.ndarray:
        """Send image to Triton and return raw softmax probabilities."""
        if self._client is None:
            raise ValueError("TritonAdapter not initialised — call load_model() first")

        try:
            import tritonclient.http as httpclient

            # Build Triton InferInput
            infer_input = httpclient.InferInput(
                name="input_1",
                shape=list(image_array.shape),   # [1, 224, 224, 3]
                datatype="FP32",
            )
            infer_input.set_data_from_numpy(image_array, binary_data=True)

            # Build output request
            infer_output = httpclient.InferRequestedOutput(
                name="dense_1", binary_data=True
            )

            # Run inference
            response = self._client.infer(
                model_name=self.model_name,
                model_version=self.model_version,
                inputs=[infer_input],
                outputs=[infer_output],
            )

            result = response.as_numpy("dense_1")   # shape (1, 15)
            logger.info(
                f"[TritonAdapter] Inference OK — top class={np.argmax(result)}  "
                f"confidence={np.max(result):.4f}"
            )
            print(
                f"[TritonAdapter] Routed through Triton — "
                f"class={np.argmax(result)}  conf={np.max(result):.4f}"
            )
            return result

        except Exception as exc:
            logger.error(f"[TritonAdapter] Inference error: {exc}")
            raise

    # ─────────────────────────────────────────────────────────────────────────
    def get_model_info(self) -> dict:
        base = super().get_model_info()
        base.update(
            {
                "framework": "triton",
                "triton_url": self.triton_url,
                "model_name": self.model_name,
                "model_version": self.model_version,
                "backend": "onnxruntime",
            }
        )
        return base
