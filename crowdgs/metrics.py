"""Image metrics for Tables 1-3: PSNR, SSIM, LPIPS (Supp. G).

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1].
Decisions not in the paper are recorded in docs/decisions.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.metrics import structural_similarity


def to_float(img) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a.astype(np.float64) / 255.0
    return a.astype(np.float64)


def composite(rgb, alpha, background=1.0) -> np.ndarray:
    """Composite an RGB render with alpha (HxW or HxWx1) onto a flat background."""
    rgb, a = to_float(rgb), to_float(alpha)
    if a.ndim == 2:
        a = a[..., None]
    return rgb * a + background * (1.0 - a)


def psnr(pred, gt, mask=None, data_range: float = 1.0) -> float:
    """PSNR in dB (Eq. 13-14). With mask, only pixels where mask is true count."""
    p, g = to_float(pred), to_float(gt)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    err = (p - g) ** 2
    if mask is not None:
        m = np.asarray(mask).astype(bool)
        if not m.any():
            raise ValueError("mask is empty")
        err = err[m]
    mse = float(err.mean())
    return float("inf") if mse == 0 else float(10.0 * np.log10(data_range ** 2 / mse))


def ssim(pred, gt, data_range: float = 1.0) -> float:
    """SSIM (Eq. 15), skimage default 7x7 uniform window, averaged over channels."""
    p, g = to_float(pred), to_float(gt)
    return float(structural_similarity(p, g, channel_axis=-1, data_range=data_range))


class LPIPS:
    """LPIPS with a VGG-16 backbone (the paper's choice, Supp. G).

    normalize=True maps [0,1] inputs to [-1,1] as the lpips package expects.
    normalize=False feeds [0,1] directly; it is wrong usage, but kept as a
    variant to test whether it explains Table 1's LPIPS of about 1.
    """

    def __init__(self, net: str = "vgg", device: str | None = None,
                 normalize: bool = True):
        import lpips
        import torch

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        self.normalize = normalize

    def _tensor(self, img):
        t = self._torch.from_numpy(to_float(img)).float().permute(2, 0, 1)[None]
        t = t.to(self.device)
        return t * 2.0 - 1.0 if self.normalize else t

    def __call__(self, pred, gt) -> float:
        with self._torch.no_grad():
            return float(self.model(self._tensor(pred), self._tensor(gt)).item())


@dataclass
class ViewScores:
    psnr: list[float]
    ssim: list[float]
    lpips: list[float]

    def summary(self) -> dict[str, float]:
        out = {}
        for name in ("psnr", "ssim", "lpips"):
            v = np.asarray(getattr(self, name), dtype=np.float64)
            if len(v):
                out[f"{name}_mean"] = float(v.mean())
                out[f"{name}_std"] = float(v.std())
        return out


def evaluate_views(preds, gts, lpips_fn: LPIPS | None = None, masks=None) -> ViewScores:
    """Score matched lists of rendered views (e.g. the 24 orbit views).

    masks (optional) restrict PSNR to the person region; SSIM and LPIPS always
    use the full image.
    """
    if len(preds) != len(gts):
        raise ValueError("preds and gts differ in length")
    scores = ViewScores([], [], [])
    for i, (p, g) in enumerate(zip(preds, gts)):
        scores.psnr.append(psnr(p, g, None if masks is None else masks[i]))
        scores.ssim.append(ssim(p, g))
        if lpips_fn is not None:
            scores.lpips.append(lpips_fn(p, g))
    return scores
