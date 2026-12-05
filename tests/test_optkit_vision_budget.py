import io

from PIL import Image

from tools.optkit.vision_budget import expected_tokens, resized_png, rotated


def test_expected_tokens():
    assert expected_tokens(448) == 196   # 14 x 14 merged patches
    assert expected_tokens(320) == 100
    assert expected_tokens(256) == 64    # exactly the 65536-pixel floor
    assert expected_tokens(224) == 64    # below the floor is raised to it
    assert expected_tokens(896) == 784


def test_resize_and_rotation():
    png = io.BytesIO()
    Image.new("RGB", (448, 448), "white").save(png, "PNG")
    assert Image.open(io.BytesIO(resized_png(png.getvalue(), 256))).size == (256, 256)
    assert Image.open(io.BytesIO(resized_png(png.getvalue(), 896))).size == (896, 896)
    assert rotated([1, 2, 3], 1) == [2, 3, 1] and rotated([1, 2, 3], 3) == [1, 2, 3]


def test_native_case_matches_eval_render_at_448():
    from evals.tasks import vision_case
    from tools.optkit.vision_budget import native_case

    for i in range(6):
        assert native_case(i, 0, 448) == vision_case(i, 0)
    png, q, ans, kind = native_case(1, 0, 256)
    assert Image.open(io.BytesIO(png)).size == (256, 256) and kind == "number" and (q, ans)[1]
