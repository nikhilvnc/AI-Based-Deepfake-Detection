from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from PIL import Image
from backend.detector import Detector
from backend.evidence import gradcam_evidence


def test_gradcam_uses_patch_gradients_and_removes_hook():
    layer = nn.Identity()
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = nn.Parameter(torch.arange(10,dtype=torch.float32).reshape(1,5,2))
            self.vit = SimpleNamespace(encoder=SimpleNamespace(layer=[SimpleNamespace(layernorm_before=layer)]))
        def forward(self, **kwargs):
            tokens = layer(self.tokens)
            fake = tokens[:,1:].sum((1,2))
            return SimpleNamespace(logits=torch.stack([-fake,fake],dim=1))
    detector = Detector()
    detector.model = Model()
    detector.processor = lambda **kwargs: {}
    detector.predict = lambda image: .5
    heat = detector.gradcam(Image.new('RGB',(224,224)))
    assert heat.shape == (2,2) and np.isfinite(heat).all()
    assert heat[1,1] == 1 and heat[0,0] < heat[1,1]
    assert not layer._forward_hooks
    assert detector.model.tokens.grad is None


def test_zero_gradcam_does_not_paint_false_evidence():
    detector = SimpleNamespace(gradcam=lambda image: np.zeros((14,14),dtype=np.float32))
    from backend.evidence import jpeg
    crop = Image.new('RGB',(224,224),'gray')
    metadata, asset = gradcam_evidence(crop,detector)
    assert not metadata['has_visible_support']
    assert metadata['method'] == 'vit_gradcam'
    assert asset == jpeg(crop)


def test_gradcam_renders_blue_low_and_red_high_with_original_aspect():
    import io
    heat = np.tile(np.linspace(0,1,14,dtype=np.float32),(14,1))
    detector = SimpleNamespace(gradcam=lambda image: heat)
    crop = Image.new('RGB',(320,160),(128,128,128))
    metadata, asset = gradcam_evidence(crop,detector,preserve_aspect=True)
    rendered = np.asarray(Image.open(io.BytesIO(asset)))
    assert rendered.shape == (160,320,3)
    assert metadata['colormap'] == 'JET'
    assert metadata['overlay_opacity'] == .5
    assert rendered[80,0,2] > rendered[80,0,0] + 40
    assert rendered[80,-1,0] > rendered[80,-1,2] + 40
    assert np.array_equal(heat,detector.gradcam(crop))
