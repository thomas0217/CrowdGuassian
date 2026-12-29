import numpy as np
import pytest

from crowdgs.occlusion import (EvalMaskConfig, MaskConfig, apply_occlusion,
                               line_cut_mask, occlusion_ratio, sample_eval_mask,
                               sample_training_mask)

H, W = 896, 640


def person_mask():
    m = np.zeros((H, W), np.uint8)
    m[100:800, 220:420] = 1  # a 700x200 "body"
    return m


def keypoints():
    return np.array([[320, 300], [300, 450], [340, 600], [280, 700], [360, 200]], float)


def test_training_mask_is_binary_and_seeded():
    a = sample_training_mask((H, W), keypoints(), rng=0)
    b = sample_training_mask((H, W), keypoints(), rng=0)
    assert a.mask.dtype == np.uint8 and set(np.unique(a.mask)) <= {0, 1}
    assert np.array_equal(a.mask, b.mask)


def test_final_mask_contains_union_of_components():
    for seed in range(20):
        r = sample_training_mask((H, W), keypoints(), rng=seed)
        union = r.ellipse | r.bezier | r.line
        assert not np.any(union & ~r.mask.astype(bool))  # closing+dilation only grows


def test_ellipses_present_when_keypoints_given():
    r = sample_training_mask((H, W), keypoints(), MaskConfig(max_bezier=0, line_prob=0), rng=1)
    assert r.ellipse.any() and not r.bezier.any() and not r.line.any()


def test_no_keypoints_means_no_ellipses():
    r = sample_training_mask((H, W), None, rng=2)
    assert not r.ellipse.any()


def test_line_cut_never_exceeds_70_percent():
    cfg = MaskConfig(line_prob=1.0)
    rng = np.random.default_rng(3)
    for _ in range(200):
        m = line_cut_mask((H, W), cfg, rng)
        assert m.mean() <= 0.7 + 1e-9


def test_line_prob_zero_gives_empty():
    m = line_cut_mask((H, W), MaskConfig(line_prob=0.0), np.random.default_rng(0))
    assert not m.any()


def test_ref_height_scales_ellipses():
    cfg_small = MaskConfig(max_bezier=0, line_prob=0, morph_iters=0, ref_height=H * 4)
    cfg_full = MaskConfig(max_bezier=0, line_prob=0, morph_iters=0, ref_height=H)
    small = sample_training_mask((H, W), keypoints(), cfg_small, rng=5).mask.sum()
    full = sample_training_mask((H, W), keypoints(), cfg_full, rng=5).mask.sum()
    assert small < full


def test_apply_occlusion_fills_only_mask():
    img = np.zeros((H, W, 3), np.uint8)
    m = np.zeros((H, W), np.uint8)
    m[:10, :10] = 1
    out = apply_occlusion(img, m, fill=255)
    assert (out[:10, :10] == 255).all() and (out[10:, 10:] == 0).all()
    assert (img == 0).all()  # input untouched


@pytest.mark.parametrize("kind", ["rect", "bezier"])
@pytest.mark.parametrize("ratio", [0.2, 0.4, 0.6])
def test_eval_mask_hits_target_ratio(kind, ratio):
    pm = person_mask()
    cfg = EvalMaskConfig()
    for seed in range(3):
        m, r = sample_eval_mask(pm, ratio, kind, cfg, rng=seed)
        assert abs(r - ratio) <= cfg.tolerance
        assert abs(occlusion_ratio(m, pm) - r) < 1e-12


def test_eval_mask_rejects_empty_person():
    with pytest.raises(ValueError):
        sample_eval_mask(np.zeros((H, W), np.uint8), 0.4, "rect", rng=0)
