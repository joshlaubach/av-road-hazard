"""Phone photos with an EXIF orientation tag are analyzed upright (api/pipeline.py decode_image).

A phone often stores a portrait photo as landscape pixels plus a tag that says how to turn them.
Browsers apply the tag when they show the photo, so the boxes drawn on the page line up only if
the API turns the pixels the same way before any model sees them. If the decoded pixels equal the
photo turned by hand, every box a model draws on them is in the coordinates the viewer sees.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from api.pipeline import decode_image

client = TestClient(app)

# How a viewer turns the stored pixels for each EXIF orientation value, as np.rot90's k:
# 3 = half a turn, 6 = a quarter turn clockwise, 8 = a quarter turn counter-clockwise.
TURNS = {3: 2, 6: -1, 8: 1}


def _photo(orientation: int | None = None) -> bytes:
    """A 200 x 100 JPEG (width x height), gray with a red block in the stored top-left corner."""
    pixels = np.full((100, 200, 3), 40, dtype=np.uint8)
    pixels[:20, :40] = (255, 0, 0)
    out = io.BytesIO()
    if orientation is None:
        Image.fromarray(pixels).save(out, format="JPEG", quality=95)
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation  # the EXIF Orientation tag
        Image.fromarray(pixels).save(out, format="JPEG", quality=95, exif=exif.tobytes())
    return out.getvalue()


@pytest.mark.parametrize("orientation", sorted(TURNS))
def test_a_tagged_photo_decodes_to_the_photo_turned_by_hand(orientation: int) -> None:
    # Same pixels, same encoder settings: only the tag differs, so the decoded arrays must match
    # exactly once the untagged one is turned the way the tag says.
    turned_by_hand = np.rot90(decode_image(_photo()), TURNS[orientation])
    np.testing.assert_array_equal(decode_image(_photo(orientation)), turned_by_hand)


def test_a_quarter_turn_photo_is_portrait_with_the_red_corner_where_the_viewer_sees_it() -> None:
    frame = decode_image(_photo(6))
    assert frame.shape == (200, 100, 3)  # (height, width, channels): portrait, as browsers show it
    red, green = frame[5, 95, 0], frame[5, 95, 1]
    assert red > 200 and green < 60  # the stored top-left block is now top-right
    assert frame[5, 5, 0] < 100  # and the top-left corner is gray


def test_a_half_turn_photo_keeps_its_size_and_moves_the_red_corner_to_the_bottom_right() -> None:
    frame = decode_image(_photo(3))
    assert frame.shape == (100, 200, 3)
    assert frame[95, 195, 0] > 200 and frame[5, 5, 0] < 100


def test_the_record_reports_the_upright_size_so_page_boxes_line_up() -> None:
    # image_size is (width, height) of the upright photo, which is what the page scales boxes by.
    rec = client.post("/analyze", files={"file": ("phone.jpg", _photo(6), "image/jpeg")})
    assert rec.status_code == 200
    assert rec.json()["image_size"] == [100, 200]


def test_an_untagged_photo_is_unchanged() -> None:
    frame = decode_image(_photo())
    assert frame.shape == (100, 200, 3) and frame[5, 5, 0] > 200
