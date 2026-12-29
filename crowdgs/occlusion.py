"""Synthetic occlusion masks.

Training masks follow CrowdGaussian Supp. A (Eq. 7-10): keypoint ellipses,
quadratic Bezier bands and an optional half-plane cut, unioned and then
smoothed with morphological closing + dilation.

Evaluation masks follow Supp. D (Bezier curves or rectangles) and Table 2
(target occlusion ratios 20/40/60%).

Every value the paper does not give is a config field marked NOT IN PAPER;
see docs/decisions.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

# MediaPipe Pose has 33 landmarks; 0-10 are face/head, 11-32 are torso and limbs.
BODY_LANDMARKS = tuple(range(11, 33))


@dataclass
class MaskConfig:
    # Eq. 7: ellipse semi-axes in pixels, K = 5.
    ellipse_axis_range: tuple[float, float] = (30.0, 100.0)
    max_ellipses: int = 5
    min_ellipses: int = 1  # NOT IN PAPER: paper says "up to K"
    # Eq. 8: N_b ~ U{0, 5} quadratic Bezier bands.
    max_bezier: int = 5
    bezier_thickness_range: tuple[float, float] = (20.0, 60.0)  # NOT IN PAPER (pixels)
    bezier_samples: int = 64
    # Eq. 9: half-plane cut with p = 0.5, chosen side <= 70% of the image.
    line_prob: float = 0.5
    max_line_ratio: float = 0.7
    # Eq. 10 post-processing: 5x5 kernel, 3 iterations.
    morph_kernel: int = 5
    morph_iters: int = 3
    # NOT IN PAPER: image height the pixel sizes refer to; None = use them as is.
    ref_height: int | None = None


@dataclass
class OcclusionResult:
    mask: np.ndarray  # final mask, uint8 {0,1}, 1 = occluded
    ellipse: np.ndarray
    bezier: np.ndarray
    line: np.ndarray


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _scale(cfg: MaskConfig, h: int) -> float:
    return 1.0 if cfg.ref_height is None else h / cfg.ref_height


def ellipse_mask(shape, keypoints, cfg: MaskConfig, rng) -> np.ndarray:
    """Eq. 7: rotated ellipses centred on randomly chosen body keypoints."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    if keypoints is None or len(keypoints) == 0:
        return m
    s = _scale(cfg, h)
    n = min(int(rng.integers(cfg.min_ellipses, cfg.max_ellipses + 1)), len(keypoints))
    for i in rng.choice(len(keypoints), size=n, replace=False):
        x, y = keypoints[i]
        ax, ay = rng.uniform(*cfg.ellipse_axis_range, size=2) * s
        angle = rng.uniform(0.0, 360.0)
        cv2.ellipse(m, (int(round(x)), int(round(y))),
                    (max(1, int(round(ax))), max(1, int(round(ay)))),
                    angle, 0, 360, 1, thickness=-1)
    return m


def quad_bezier(c0, c1, c2, t: np.ndarray) -> np.ndarray:
    t = t[:, None]
    return (1 - t) ** 2 * c0 + 2 * (1 - t) * t * c1 + t ** 2 * c2


def draw_bezier_band(m: np.ndarray, ctrl, thickness: float, samples: int) -> None:
    """Rasterise a thick quadratic Bezier curve into m (in place)."""
    pts = quad_bezier(*ctrl, np.linspace(0.0, 1.0, samples))
    cv2.polylines(m, [np.round(pts).astype(np.int32)], isClosed=False, color=1,
                  thickness=max(1, int(round(thickness))))


def bezier_mask(shape, cfg: MaskConfig, rng) -> np.ndarray:
    """Eq. 8: N_b bands with control points uniform over the image."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    s = _scale(cfg, h)
    for _ in range(int(rng.integers(0, cfg.max_bezier + 1))):
        ctrl = rng.uniform([0.0, 0.0], [w, h], size=(3, 2))
        thick = rng.uniform(*cfg.bezier_thickness_range) * s
        draw_bezier_band(m, ctrl, thick, cfg.bezier_samples)
    return m


def line_cut_mask(shape, cfg: MaskConfig, rng) -> np.ndarray:
    """Eq. 9: with prob p, occlude one half-plane whose area is <= max_line_ratio."""
    h, w = shape
    if rng.random() >= cfg.line_prob:
        return np.zeros((h, w), np.uint8)
    while True:
        (x1, y1), (x2, y2) = rng.uniform([0.0, 0.0], [w, h], size=(2, 2))
        if (x1, y1) != (x2, y2):
            break
    yy, xx = np.mgrid[0:h, 0:w]
    pos = (yy - y1) * (x2 - x1) - (xx - x1) * (y2 - y1) > 0
    sides = [side for side in (pos, ~pos) if side.mean() <= cfg.max_line_ratio]
    # The two sides sum to the whole image, so at least one is <= 50%.
    return sides[int(rng.integers(len(sides)))].astype(np.uint8)


def sample_training_mask(shape, keypoints=None, cfg: MaskConfig | None = None,
                         rng=None) -> OcclusionResult:
    """Eq. 10: union of the three components, then closing + dilation."""
    cfg = cfg or MaskConfig()
    rng = _rng(rng)
    e = ellipse_mask(shape, keypoints, cfg, rng)
    b = bezier_mask(shape, cfg, rng)
    l = line_cut_mask(shape, cfg, rng)
    union = e | b | l
    k = np.ones((cfg.morph_kernel, cfg.morph_kernel), np.uint8)
    m = cv2.morphologyEx(union, cv2.MORPH_CLOSE, k, iterations=cfg.morph_iters)
    m = cv2.dilate(m, k, iterations=cfg.morph_iters)
    return OcclusionResult(mask=m, ellipse=e, bezier=b, line=l)


def apply_occlusion(image: np.ndarray, mask: np.ndarray, fill=255) -> np.ndarray:
    """Return a copy of image with occluded pixels set to fill.

    NOT IN PAPER: fill value. Default white matches HuGe100K / THuman renders.
    """
    out = image.copy()
    out[mask.astype(bool)] = fill
    return out


# ---------------------------------------------------------------- evaluation

@dataclass
class EvalMaskConfig:
    tolerance: float = 0.02                      # NOT IN PAPER
    rect_aspect_range: tuple[float, float] = (0.5, 2.0)  # NOT IN PAPER
    bezier_count_range: tuple[int, int] = (1, 3)        # NOT IN PAPER
    bezier_samples: int = 64
    bisect_steps: int = 40
    max_tries: int = 50


def occlusion_ratio(mask: np.ndarray, person_mask: np.ndarray) -> float:
    """Fraction of person pixels that are occluded (our Table 2 definition)."""
    person = person_mask.astype(bool)
    n = person.sum()
    if n == 0:
        raise ValueError("person_mask is empty")
    return float((mask.astype(bool) & person).sum() / n)


def _rect(shape, center, height, aspect) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    hh, hw = height / 2.0, height * aspect / 2.0
    cx, cy = center
    x0, x1 = int(np.floor(cx - hw)), int(np.ceil(cx + hw))
    y0, y1 = int(np.floor(cy - hh)), int(np.ceil(cy + hh))
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    return m


def _bezier_set(shape, ctrls, thickness, samples) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for c in ctrls:
        draw_bezier_band(m, c, thickness, samples)
    return m


def sample_eval_mask(person_mask: np.ndarray, target_ratio: float,
                     kind: Literal["rect", "bezier"],
                     cfg: EvalMaskConfig | None = None, rng=None):
    """Occlusion mask covering target_ratio of the person (within tolerance).

    The shape is drawn at random, then one size parameter (rectangle height or
    band thickness) is found by bisection; coverage grows with that parameter.
    Returns (mask, achieved_ratio).
    """
    cfg = cfg or EvalMaskConfig()
    rng = _rng(rng)
    if not 0.0 < target_ratio < 1.0:
        raise ValueError("target_ratio must be in (0, 1)")
    h, w = person_mask.shape
    ys, xs = np.nonzero(person_mask)
    if len(xs) == 0:
        raise ValueError("person_mask is empty")
    x_lo, x_hi, y_lo, y_hi = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    hi_size = 2.0 * max(h, w)

    for _ in range(cfg.max_tries):
        if kind == "rect":
            i = int(rng.integers(len(xs)))
            center, aspect = (xs[i], ys[i]), rng.uniform(*cfg.rect_aspect_range)
            make = lambda s: _rect((h, w), center, s, aspect)
        elif kind == "bezier":
            # NOT IN PAPER: control points inside the person bbox so bands cross the body.
            n = int(rng.integers(cfg.bezier_count_range[0], cfg.bezier_count_range[1] + 1))
            ctrls = rng.uniform([x_lo, y_lo], [x_hi, y_hi], size=(n, 3, 2))
            make = lambda s: _bezier_set((h, w), ctrls, s, cfg.bezier_samples)
        else:
            raise ValueError(f"unknown kind {kind!r}")

        if occlusion_ratio(make(hi_size), person_mask) < target_ratio - cfg.tolerance:
            continue  # this shape can never cover enough; draw another
        lo, hi = 0.0, hi_size
        for _ in range(cfg.bisect_steps):
            mid = (lo + hi) / 2
            if occlusion_ratio(make(mid), person_mask) < target_ratio:
                lo = mid
            else:
                hi = mid
        for s in (hi, lo):
            m = make(s)
            r = occlusion_ratio(m, person_mask)
            if abs(r - target_ratio) <= cfg.tolerance:
                return m, r
    raise RuntimeError(f"could not reach ratio {target_ratio} with kind={kind}")


# ---------------------------------------------------------------- keypoints

class MediaPipeBodyKeypoints:
    """Body keypoints (head excluded) from MediaPipe Pose Landmarker.

    Needs the `mediapipe` package and a .task model file, e.g.
    checkpoints/mediapipe/pose_landmarker_heavy.task.
    """

    def __init__(self, model_path: str, min_visibility: float = 0.5,
                 segmentation: bool = True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            output_segmentation_masks=segmentation, num_poses=1)
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.min_visibility = min_visibility

    def __call__(self, image_rgb: np.ndarray):
        """Return (keypoints (N,2) in pixels, person mask (H,W) uint8 or None)."""
        h, w = image_rgb.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(image_rgb))
        res = self._landmarker.detect(img)
        if not res.pose_landmarks:
            return np.zeros((0, 2)), None
        kps = []
        for idx in BODY_LANDMARKS:
            lm = res.pose_landmarks[0][idx]
            x, y = lm.x * w, lm.y * h
            if (lm.visibility or 0) >= self.min_visibility and 0 <= x < w and 0 <= y < h:
                kps.append((x, y))
        seg = None
        if res.segmentation_masks:
            seg = (res.segmentation_masks[0].numpy_view() > 0.5).astype(np.uint8)
            seg = seg.reshape(h, w)
        return np.asarray(kps, dtype=np.float64).reshape(-1, 2), seg
