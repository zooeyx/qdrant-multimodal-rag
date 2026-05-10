from pathlib import Path

# Apple Vision via ocrmac — native to macOS, no network or extra models needed.
from ocrmac import ocrmac


def extract_text(image_path: str | Path, *, min_confidence: float = 0.4) -> str:
    """Return concatenated OCR text from an image, sorted top-to-bottom, left-to-right."""
    annotations = ocrmac.OCR(str(image_path), recognition_level="accurate").recognize()
    # annotations: list[(text, confidence, [x, y, w, h])] in normalized image coords
    rows = [(text.strip(), conf, bbox) for text, conf, bbox in annotations if text.strip() and conf >= min_confidence]
    if not rows:
        return ""
    # Sort top-to-bottom (y descending in Vision's bottom-left coord system), then left-to-right
    rows.sort(key=lambda r: (-r[2][1], r[2][0]))
    return "\n".join(text for text, _, _ in rows)
