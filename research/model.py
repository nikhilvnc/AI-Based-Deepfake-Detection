"""Local frozen pretrained ViT with trainable bottleneck and localization head.

This is an experimental adapter baseline, not a reproduction of GenD.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from backend.detector import MODEL_DIR
from pathlib import Path
import hashlib

RESNET_WEIGHTS = Path(__file__).resolve().parents[1] / 'models/imagenet/resnet18-f37072fd.pth'


def resnet_weight_digest():
    digest = hashlib.sha256(RESNET_WEIGHTS.read_bytes()).hexdigest()
    if not digest.startswith('f37072fd'):
        raise ValueError('ResNet18 weights fail the official filename SHA-256 prefix check')
    return digest


class EvidenceDetector(nn.Module):
    def __init__(self, backbone='vit_adapter', pretrained=True):
        super().__init__()
        self.kind = backbone
        if backbone == 'vit_adapter':
            from transformers import ViTConfig, ViTModel
            config = ViTConfig.from_pretrained(MODEL_DIR, local_files_only=True)
            self.encoder = (ViTModel.from_pretrained(MODEL_DIR, local_files_only=True, add_pooling_layer=False)
                            if pretrained else ViTModel(config, add_pooling_layer=False))
            self.encoder.requires_grad_(False)
            width = config.hidden_size
            self.adapter = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width))
        elif backbone == 'resnet18':
            from torchvision.models import resnet18
            network = resnet18(weights=None)
            if pretrained:
                resnet_weight_digest()
                network.load_state_dict(torch.load(RESNET_WEIGHTS, map_location='cpu', weights_only=True))
            self.encoder = nn.Sequential(*list(network.children())[:-2])
            width = 512
            self.register_buffer('imagenet_mean', torch.tensor([.485,.456,.406])[None,:,None,None])
            self.register_buffer('imagenet_std', torch.tensor([.229,.224,.225])[None,:,None,None])
        elif backbone == 'cnn':
            # Explicit from-scratch control; no implied ImageNet pretraining.
            self.encoder = nn.Sequential(nn.Conv2d(3,32,3,2,1), nn.ReLU(), nn.Conv2d(32,64,3,2,1),
                                         nn.ReLU(), nn.Conv2d(64,128,3,2,1), nn.ReLU())
            width = 128
        else:
            raise ValueError('Unknown backbone')
        self.classifier = nn.Linear(width, 1)
        self.localizer = nn.Conv2d(width, 1, 1)

    def forward(self, pixels):
        if self.kind == 'resnet18':
            # Shared geometric resize preserves crop/mask coordinates; convert the
            # common [-1,1] input to the official ImageNet channel normalization.
            pixels = ((pixels+1)/2-self.imagenet_mean)/self.imagenet_std
        if self.kind == 'vit_adapter':
            self.encoder.eval()
            with torch.no_grad():
                tokens = self.encoder(pixel_values=pixels).last_hidden_state
            tokens = tokens + self.adapter(tokens)
            side = int((tokens.shape[1]-1)**.5)
            spatial = tokens[:,1:].transpose(1,2).reshape(-1,tokens.shape[-1],side,side)
            pooled = tokens[:,0]
        else:
            spatial = self.encoder(pixels)
            pooled = spatial.mean((2,3))
        return self.classifier(pooled).squeeze(-1), F.interpolate(self.localizer(spatial), (224,224), mode='bilinear', align_corners=False).squeeze(1)


def pixels(image):
    array = np.asarray(image.convert('RGB').resize((224,224), Image.Resampling.BILINEAR), dtype=np.float32).copy()
    return torch.from_numpy(array).permute(2,0,1) / 127.5 - 1


def load_checkpoint(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = EvidenceDetector(checkpoint['backbone'], pretrained=False).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), checkpoint
