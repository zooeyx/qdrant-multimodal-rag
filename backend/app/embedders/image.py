from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from ..config import resolve_device, settings

# SigLIP 2 quirk (HF transformers#43054): text inputs must be padded to 64 tokens
# or quality silently degrades.
_SIGLIP_TEXT_MAX = 64


class ImageEmbedder:
    def __init__(self) -> None:
        self.device = resolve_device()
        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(settings.image_model, torch_dtype=torch_dtype).to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(settings.image_model)

    @torch.inference_mode()
    def embed_image(self, path: str | Path) -> list[float]:
        img = Image.open(path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        feats = _as_tensor(self.model.get_image_features(**inputs), kind="image")
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats[0].float().cpu().tolist()

    @torch.inference_mode()
    def embed_text(self, text: str) -> list[float]:
        inputs = self.processor(
            text=[text],
            padding="max_length",
            max_length=_SIGLIP_TEXT_MAX,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        feats = _as_tensor(self.model.get_text_features(**inputs), kind="text")
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats[0].float().cpu().tolist()


def _as_tensor(out, *, kind: str) -> torch.Tensor:
    """transformers 5.x returns BaseModelOutputWithPooling; older returns Tensor."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds" if kind == "image" else "text_embeds", "pooler_output", "last_hidden_state"):
        v = getattr(out, attr, None)
        if v is not None:
            return v if v.dim() == 2 else v.mean(dim=1)  # pool seq dim if needed
    raise RuntimeError(f"unexpected SigLIP output: {type(out).__name__}")
