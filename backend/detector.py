"""Local CPU baseline. No remote inference and no synthetic fallback scores."""
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "dima806/deepfake_vs_real_image_detection"
REVISION = "3dbad027299b3fd3c100a452fd7ef2549a0c54f3"
MODEL_DIR = ROOT / "models" / "baseline-vit"


class Detector:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.processor = None

    def predict(self, image):
        return self.predict_many([image])[0]

    def gradcam(self, image):
        """Fake-logit Grad-CAM on patch tokens before final attention."""
        import numpy as np
        import torch
        self.predict(image)  # Initialize through the same verified preprocessing path.
        with self.lock, torch.enable_grad():
            activations = []
            layer = self.model.vit.encoder.layer[-1].layernorm_before
            handle = layer.register_forward_hook(lambda module, args, output: activations.append(output))
            try:
                inputs = self.processor(images=[image], return_tensors='pt')
                logits = self.model(**inputs).logits
                gradient, = torch.autograd.grad(logits[0, 1], activations[0])
                patches = activations[0][:, 1:]
                weights = gradient[:, 1:].mean(dim=1, keepdim=True)
                cam = (patches * weights).sum(dim=-1).relu()
                side = int(cam.shape[1] ** .5)
                heat = cam[0].reshape(side, side).detach().cpu().numpy()
                maximum = float(heat.max())
                return heat / maximum if maximum > 1e-12 else np.zeros_like(heat)
            finally:
                handle.remove()

    def predict_many(self, images):
        import torch
        from transformers import ViTImageProcessor, ViTForImageClassification

        with self.lock:
            if self.model is None:
                torch.set_num_threads(2)
                self.processor = ViTImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
                self.model = ViTForImageClassification.from_pretrained(
                    MODEL_DIR, local_files_only=True, use_safetensors=True
                ).eval()
                labels = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
                if labels != {0: "real", 1: "fake"}:
                    self.model = None
                    raise RuntimeError("Checkpoint label mapping does not match the verified baseline.")
            inputs = self.processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                probabilities = self.model(**inputs).logits.softmax(dim=-1)
            return probabilities[:, 1].tolist()


detector = Detector()
