"""
Predict endpoint: POST /predict

Accepts a batch of up to 32 base64-encoded CIFAR-10 images and returns
predicted class indices with confidence scores.
"""

import base64
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torchvision.transforms as transforms
from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter()

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

_infer_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

_cached_model: Optional[Any] = None
_cached_model_path: Optional[str] = None


def _load_model(model_path: Path) -> Any:
    """Load and cache the SelfPruningNet checkpoint."""
    global _cached_model, _cached_model_path
    if str(model_path) != _cached_model_path or _cached_model is None:
        from models.network import SelfPruningNet
        model = SelfPruningNet()
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        _cached_model = model
        _cached_model_path = str(model_path)
        logger.info("Model loaded from %s for inference.", model_path)
    return _cached_model


class PredictRequest(BaseModel):
    images: List[str] = Field(
        ..., min_length=1, max_length=32,
        description="List of base64-encoded image bytes (PNG/JPEG)."
    )
    run_id: Optional[str] = Field(
        default=None,
        description="Which run's model checkpoint to use.  "
                    "Omit to use the most recent completed run.",
    )


class Prediction(BaseModel):
    class_index: int
    class_name: str
    confidence: float


@router.post("/predict")
async def predict(req: PredictRequest, request: Request) -> Dict[str, Any]:
    """Run async batch inference on up to 32 CIFAR-10 images."""
    outputs_dir: Path = request.app.state.outputs_dir

    # Resolve model checkpoint
    if req.run_id:
        model_path = outputs_dir / f"model_{req.run_id}.pt"
    else:
        # Pick the most recently modified checkpoint
        checkpoints = sorted(outputs_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
        if not checkpoints:
            raise HTTPException(
                status_code=404,
                detail="No trained model found.  Run POST /train first.",
            )
        model_path = checkpoints[-1]

    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {model_path}")

    model = _load_model(model_path)

    # Decode and preprocess images
    tensors: List[torch.Tensor] = []
    for i, b64 in enumerate(req.images):
        try:
            img_bytes = base64.b64decode(b64)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            tensors.append(_infer_transform(img))
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to decode image {i}: {exc}",
            )

    batch = torch.stack(tensors)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        confidences, class_indices = probs.max(dim=1)

    predictions: List[Prediction] = [
        Prediction(
            class_index=int(class_indices[i]),
            class_name=CIFAR10_CLASSES[int(class_indices[i])],
            confidence=round(float(confidences[i]), 4),
        )
        for i in range(len(tensors))
    ]

    return {
        "model_path": str(model_path),
        "num_images": len(tensors),
        "predictions": [p.model_dump() for p in predictions],
    }
