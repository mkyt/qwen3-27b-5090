"""imageproc.py without transformers: the banded resize is PIL's single resize call, pixel for pixel."""

import io
import pathlib
import random
import sys

import pytest
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import imageproc  # noqa: E402

rng = random.Random(0)
SIZES = [((w, h), (rw, rh)) for w, h, rw, rh in
         [(4032, 3024, 2336, 1760), (3840, 2160, 2720, 1536), (100, 150, 224, 320), (640, 480, 640, 224),
          (37, 900, 32, 896), (5, 3, 64, 32)]]
SIZES += [((rng.randint(8, 900), rng.randint(8, 900)), (rng.randint(8, 700), rng.randint(8, 700))) for _ in range(40)]


@pytest.mark.parametrize("size, out", SIZES)
def test_banded_resize_is_one_resize(size, out):
    img = Image.frombytes("RGB", size, rng.randbytes(size[0] * size[1] * 3))
    assert imageproc.resize(img, out).tobytes() == img.resize(out, Image.BICUBIC).tobytes()


def encoded(img, **kw):
    buf = io.BytesIO()
    img.save(buf, "PNG", **kw)
    return buf.getvalue()


def test_rgb_decodes_and_resizes():
    img = Image.frombytes("RGB", (300, 200), rng.randbytes(300 * 200 * 3))
    assert imageproc.rgb(encoded(img), (300, 200)) == img.tobytes()
    assert imageproc.rgb(encoded(img), (96, 64)) == img.resize((96, 64), Image.BICUBIC).tobytes()


def test_rgb_puts_transparency_on_white():
    img = Image.frombytes("RGBA", (300, 200), rng.randbytes(300 * 200 * 4))
    white = Image.new("RGB", img.size, "white")
    white.paste(img, mask=img.getchannel("A"))
    assert imageproc.rgb(encoded(img), (300, 200)) == white.tobytes()
    assert imageproc.rgb(encoded(img), (96, 64)) == white.resize((96, 64), Image.BICUBIC).tobytes()


def test_rgb_transparent_modes():
    w = (255, 255, 255)
    rgba = Image.new("RGBA", (2, 1), (200, 10, 10, 0))  # (the color under the transparent pixel must not show)
    rgba.putpixel((1, 0), (10, 200, 10, 255))
    la = Image.new("LA", (2, 1), (77, 0))
    la.putpixel((1, 0), (77, 255))
    p = Image.new("P", (2, 1), 0)
    p.putpalette([200, 10, 10, 10, 200, 10])
    p.putpixel((1, 0), 1)
    rgb = p.convert("RGB")
    for data, opaque in ((encoded(rgba), (10, 200, 10)), (encoded(la), (77, 77, 77)),
                         (encoded(p, transparency=0), (10, 200, 10)),
                         (encoded(rgb, transparency=(200, 10, 10)), (10, 200, 10))):
        assert imageproc.rgb(data, (2, 1)) == bytes(w + opaque)
    assert imageproc.rgb(encoded(p), (2, 1)) == rgb.tobytes()  # (no transparency: as before)
