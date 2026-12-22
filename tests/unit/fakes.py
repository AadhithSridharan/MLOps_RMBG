"""Test doubles and helpers shared by unit tests."""

import io

from PIL import Image


class FakeModel:
    """Test double for app.model.BackgroundRemover.

    Same interface, but no torch and instant: the mask is white on the left half
    (= foreground) and black on the right half (= background).
    """

    def remove_background(self, image: Image.Image) -> tuple[Image.Image, Image.Image]:
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (0, 0, image.width // 2, image.height))
        cutout = image.convert("RGB")
        cutout.putalpha(mask)
        return cutout, mask

    def info(self) -> dict:
        return {"device": "fake"}


def make_image(size=(40, 20), fmt="PNG", **save_kwargs) -> bytes:
    """Encode a small solid-color test image."""
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()
