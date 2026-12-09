import logging
import threading
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

log = logging.getLogger(__name__)


class BackgroundRemover:
    """Wraps RMBG-2.0: image in -> alpha mask out."""

    def __init__(self, model_dir: Path, device: str = "auto", image_size: int = 1024):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.image_size = image_size
        self.model_dir = model_dir

        t0 = time.perf_counter()
        torch.set_float32_matmul_precision("high")
        self.model = AutoModelForImageSegmentation.from_pretrained(
            str(model_dir), trust_remote_code=True
        )
        self.model.to(self.device).eval()
        self.load_seconds = time.perf_counter() - t0
        log.info("Model loaded on %s in %.1fs", self.device, self.load_seconds)

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        # One GPU, one model: serialize inference so concurrent requests don't fight for VRAM.
        self._lock = threading.Lock()

    @torch.inference_mode()
    def predict_mask(self, image: Image.Image) -> Image.Image:
        """Return an 'L' mode mask the same size as the input image."""
        rgb = image.convert("RGB")
        batch = self.transform(rgb).unsqueeze(0).to(self.device)
        with self._lock:
            preds = self.model(batch)[-1].sigmoid().cpu()
        mask = transforms.ToPILImage()(preds[0].squeeze())
        return mask.resize(rgb.size, Image.BILINEAR)

    def remove_background(self, image: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Return (RGBA cut-out, mask)."""
        mask = self.predict_mask(image)
        cutout = image.convert("RGB")
        cutout.putalpha(mask)
        return cutout, mask

    def info(self) -> dict:
        gpu = torch.cuda.get_device_name(0) if self.device.type == "cuda" else None
        return {
            "device": str(self.device),
            "gpu_name": gpu,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "image_size": self.image_size,
            "load_seconds": round(self.load_seconds, 2),
        }
