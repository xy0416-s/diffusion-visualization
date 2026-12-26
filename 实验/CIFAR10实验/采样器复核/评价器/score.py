"""Offline CIFAR-10 ResNet-56 scorer for RGB images in [-1, 1].

The state-dict layer names match the pretrained PyTorch CIFAR Models release.
"""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
WEIGHT = HERE / "cifar10_resnet56-187c023a.pt"
SHA256 = "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b"
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


class Residual(nn.Module):
    def __init__(self, src, dst, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(src, dst, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(dst)
        self.conv2 = nn.Conv2d(dst, dst, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dst)
        self.downsample = (nn.Sequential(nn.Conv2d(src, dst, 1, stride=stride, bias=False),
                                         nn.BatchNorm2d(dst)) if stride != 1 else nn.Identity())

    def forward(self, x):
        residual = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))
        return torch.relu(residual + self.downsample(x))


class CifarResNet56(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        src = 16
        for level, dst in enumerate((16, 32, 64), start=1):
            blocks = []
            for i in range(9):
                stride = 2 if level > 1 and i == 0 else 1
                blocks.append(Residual(src, dst, stride))
                src = dst
            setattr(self, f"layer{level}", nn.Sequential(*blocks))
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(x.mean(dim=(2, 3)))


@lru_cache(maxsize=1)
def _model():
    with WEIGHT.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("ResNet-56 weight checksum mismatch")
    model = CifarResNet56()
    model.load_state_dict(torch.load(WEIGHT, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


@torch.inference_mode()
def predict_proba(images_np):
    """CPU float32, CIFAR-10 label order, no test-time augmentation or fitting."""
    a = np.asarray(images_np)
    if a.ndim != 4 or a.shape[1:] != (3, 32, 32) or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected finite nonempty N x 3 x 32 x 32 images")
    if not np.issubdtype(a.dtype, np.floating) or a.min() < -1.00001 or a.max() > 1.00001:
        raise ValueError("Expected floating images on [-1,1]")
    images = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    offset = torch.tensor(MEAN).reshape(1, 3, 1, 1)
    scale = torch.tensor(STD).reshape(1, 3, 1, 1)
    model = _model()
    outputs = [model(((batch * .5 + .5) - offset) / scale).softmax(1) for batch in images.split(64)]
    p = torch.cat(outputs).numpy()
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid probabilities")
    return p
