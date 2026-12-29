import numpy as np
import pytest

from crowdgs.metrics import composite, evaluate_views, psnr, ssim


def test_psnr_identical_is_inf():
    a = np.random.default_rng(0).random((32, 32, 3))
    assert psnr(a, a) == float("inf")


def test_psnr_known_value():
    a = np.zeros((10, 10, 3))
    b = np.full((10, 10, 3), 0.1)  # MSE = 0.01 -> 20 dB
    assert psnr(a, b) == pytest.approx(20.0)


def test_psnr_uint8_matches_float():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    assert psnr(a, b) == pytest.approx(psnr(a / 255.0, b / 255.0))


def test_masked_psnr_ignores_background():
    gt = np.ones((20, 20, 3))
    pred = gt.copy()
    pred[:10] = 0.9            # error only in the top half
    mask = np.zeros((20, 20), bool)
    mask[:10] = True
    assert psnr(pred, gt, mask) == pytest.approx(20.0)
    assert psnr(pred, gt) > psnr(pred, gt, mask)  # background inflates full-image PSNR


def test_ssim_identical_is_one():
    a = np.random.default_rng(2).random((32, 32, 3))
    assert ssim(a, a) == pytest.approx(1.0)


def test_composite_white_background():
    rgb = np.zeros((4, 4, 3))
    alpha = np.zeros((4, 4))
    assert (composite(rgb, alpha, 1.0) == 1.0).all()


def test_evaluate_views_summary():
    rng = np.random.default_rng(3)
    preds = [rng.random((16, 16, 3)) for _ in range(3)]
    s = evaluate_views(preds, preds).summary()
    assert s["ssim_mean"] == pytest.approx(1.0) and "lpips_mean" not in s


def test_lpips_identical_is_zero_and_different_positive():
    lp = pytest.importorskip("lpips")  # noqa: F841
    from crowdgs.metrics import LPIPS
    try:
        f = LPIPS(net="vgg", device="cpu")
    except Exception as e:  # weights download may be blocked
        pytest.skip(f"LPIPS weights unavailable: {e}")
    rng = np.random.default_rng(4)
    a, b = rng.random((64, 64, 3)), rng.random((64, 64, 3))
    assert f(a, a) == pytest.approx(0.0, abs=1e-6)
    assert f(a, b) > 0.1
