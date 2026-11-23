"""Separate whole-image AI-generation classifier; no facial-model fallback."""
import threading
from pathlib import Path

MODEL_ID = 'Ateeqq/ai-vs-human-image-detector'
REVISION = '60e82406916921b823616bee33397baab38af3f0'
MODEL_DIR = Path(__file__).resolve().parents[1] / 'models' / 'general-siglip'


class GeneralDetector:
    gradcam_method = 'siglip_gradcam'
    gradcam_layer = 'vision_model.encoder.layers[-1].layer_norm1'
    gradcam_target = 'AI-class logit'
    def __init__(self):
        self.model = None
        self.processor = None
        self.lock = threading.Lock()

    def ready(self):
        return all((MODEL_DIR / f).is_file() for f in ('config.json', 'preprocessor_config.json', 'model.safetensors'))

    def gradcam(self, image):
        import torch
        import numpy as np
        self.predict_many([image])
        with self.lock, torch.enable_grad():
            activations = []
            layer = self.model.vision_model.encoder.layers[-1].layer_norm1
            handle = layer.register_forward_hook(lambda module,args,output: activations.append(output))
            try:
                logits = self.model(**self.processor(images=[image],return_tensors='pt')).logits
                gradient, = torch.autograd.grad(logits[0,0], activations[0])
                # SigLIP has only image patches, without the ViT CLS token.
                weights = gradient.mean(dim=1,keepdim=True)
                cam = (activations[0]*weights).sum(dim=-1).relu()
                side = int(cam.shape[1] ** .5)
                heat = cam[0].reshape(side,side).detach().cpu().numpy()
                maximum = float(heat.max())
                return heat/maximum if maximum > 1e-12 else np.zeros_like(heat)
            finally:
                handle.remove()

    def predict_many(self, images):
        import torch
        from transformers import AutoImageProcessor, SiglipForImageClassification
        with self.lock:
            if self.model is None:
                torch.set_num_threads(2)
                processor = AutoImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=False)
                model = SiglipForImageClassification.from_pretrained(MODEL_DIR, local_files_only=True, use_safetensors=True).eval()
                if {int(k): v.lower() for k, v in model.config.id2label.items()} != {0: 'ai', 1: 'hum'}:
                    raise RuntimeError('Unexpected AI-image model label mapping')
                self.processor, self.model = processor, model
            with torch.inference_mode():
                inputs = self.processor(images=images, return_tensors='pt')
                return self.model(**inputs).logits.softmax(-1)[:, 0].tolist()


general_detector = GeneralDetector()
