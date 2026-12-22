"""Smoke tests: run the REAL RMBG-2.0 model on a known image and check the result makes sense.

Unit tests use a fake model, so they can't notice if the model itself breaks (wrong
preprocessing, missing sigmoid, corrupted weights, an incompatible library upgrade...).
These tests can. They're slow (model load + ~25 s CPU inference), so the image is
processed ONCE per run and shared by all tests below (scope="module").

Needs the weights in models/RMBG-2.0 (or $MODEL_DIR):  python -m app.download --dir models/RMBG-2.0

Golden mask: tests/smoke/golden/cats_mask.png is a known-good output of the pinned model.
If you change the model ON PURPOSE (new revision, different preprocessing), regenerate it:
    UPDATE_GOLDEN=1 pytest tests/smoke     (PowerShell: $env:UPDATE_GOLDEN=1; pytest tests/smoke)
then LOOK at the new PNG before committing it.
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.download import is_model_present

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "samples" / "cats.jpg"
GOLDEN = Path(__file__).parent / "golden" / "cats_mask.png"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "RMBG-2.0"))


@pytest.fixture(scope="module")
def model():
    if not is_model_present(MODEL_DIR):
        msg = f"Model weights not found at {MODEL_DIR}"
        if os.environ.get("CI"):  # GitHub Actions sets CI=true
            pytest.fail(msg)  # in CI a missing model is a broken pipeline, never a silent skip
        pytest.skip(f"{msg}. Run: python -m app.download --dir models/RMBG-2.0")

    from app.model import BackgroundRemover  # imported here: torch is slow to import

    return BackgroundRemover(MODEL_DIR, device="cpu", image_size=1024)


@pytest.fixture(scope="module")
def result(model):
    image = Image.open(SAMPLE)
    t0 = time.perf_counter()
    cutout, mask = model.remove_background(image)
    seconds = time.perf_counter() - t0
    report(f"Model load: {model.load_seconds:.1f} s, inference on {SAMPLE.name}: {seconds:.1f} s")
    return image, cutout, mask


def report(line: str) -> None:
    """Print, and also add to the GitHub Actions job summary page if running there."""
    print(line)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(f"- {line}\n")


def test_output_shapes(result):
    image, cutout, mask = result
    assert mask.mode == "L"
    assert mask.size == image.size
    assert cutout.mode == "RGBA"
    assert cutout.size == image.size
    # The cut-out's transparency must BE the mask.
    assert np.array_equal(np.asarray(cutout.getchannel("A")), np.asarray(mask))


def test_mask_is_confident(result):
    # A healthy segmentation model is sure about almost every pixel: near 0 or near 255.
    # Measured: 97.6 %. Broken preprocessing/postprocessing gives mushy grey masks (~1 %).
    a = np.asarray(result[2])
    decisive = ((a < 13) | (a > 242)).mean()
    assert decisive > 0.90, f"only {decisive:.1%} of pixels are confidently fg/bg"


def test_foreground_fraction_is_plausible(result):
    # Two cats fill about a third of the photo (measured: 35.6 %).
    fg = (np.asarray(result[2]) > 127).mean()
    assert 0.25 < fg < 0.50, f"foreground fraction {fg:.1%}"


@pytest.mark.parametrize(
    "name, xy, is_foreground",
    [
        ("left cat body", (110, 230), True),
        ("right cat body", (450, 180), True),
        ("right cat head", (410, 320), True),
        ("pink blanket", (600, 440), False),
        ("red sofa", (320, 25), False),
        ("left remote", (100, 95), False),  # objects that aren't the subject must be removed too
        ("middle remote", (350, 120), False),
    ],
)
def test_known_pixels(result, name, xy, is_foreground):
    value = result[2].getpixel(xy)
    if is_foreground:
        assert value > 200, f"{name} at {xy} should be foreground, mask={value}"
    else:
        assert value < 50, f"{name} at {xy} should be background, mask={value}"


def test_matches_golden_mask(result):
    mask = result[2]
    if os.environ.get("UPDATE_GOLDEN"):
        mask.save(GOLDEN)
        pytest.skip(f"Golden mask rewritten: {GOLDEN}. Look at it before committing!")

    new = np.asarray(mask) > 127
    ref = np.asarray(Image.open(GOLDEN)) > 127
    # IoU (Intersection over Union): overlap of the two foreground areas, 1.0 = identical.
    # Not exactly 1.0 across machines: different CPUs round floating point slightly differently.
    iou = (new & ref).sum() / (new | ref).sum()
    report(f"IoU vs golden mask: {iou:.4f}")
    assert iou > 0.97, f"mask drifted from the golden reference: IoU={iou:.4f}"
