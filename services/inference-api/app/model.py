import logging
import os
from dataclasses import dataclass

import torch
from PIL import Image
from torchvision import models, transforms

logger = logging.getLogger(__name__)

LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
URGENT_GRADE = 3

# ImageNet normalization, expected by EfficientNet
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@dataclass(frozen=True)
class Prediction:
    grade: int
    label: str
    confidence: float

    @property
    def is_urgent(self) -> bool:
        return self.grade >= URGENT_GRADE


class RetinaModel:
    def __init__(self, model_path: str | None) -> None:
        self.net = self._build()
        self.weights_loaded = self._load_weights(model_path)
        self.net.eval()

    @staticmethod
    def _build() -> torch.nn.Module:
        net = models.efficientnet_b0(weights=None)
        
        # Replace the 1000-class ImageNet head with a 5-class head
        in_features = net.classifier[1].in_features
        net.classifier[1] = torch.nn.Linear(in_features, len(LABELS))
        return net

    # Load weights from the specified path if available
    def _load_weights(self, path: str | None) -> bool:
        if path and os.path.isfile(path):
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.net.load_state_dict(state)
            logger.info("Weights loaded from %s", path)
            return True
        logger.warning("No weights at %s, running with random weights (demo mode)", path)
        return False
    
    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Prediction:
        x = PREPROCESS(image.convert("RGB")).unsqueeze(0)
        probs = torch.softmax(self.net(x), dim=1)[0]
        confidence, index = probs.max(dim=0)
        grade = int(index)
        return Prediction(grade=grade, label=LABELS[grade], confidence=round(float(confidence), 4))
