"""Thin wrapper around the official LHM code for LORM training / evaluation.

Run with the `lhm` conda env and cwd = third_party/LHM (LHM uses ./pretrained_models paths).
Set TORCHDYNAMO_DISABLE=1 (LHM decorates forward_latent_points with torch.compile).
"""
import math
import os
import sys

import numpy as np
import torch

LHM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "third_party", "LHM"))
if LHM_ROOT not in sys.path:
    sys.path.insert(0, LHM_ROOT)

EXP_TYPE = "human_lrm_sapdino_bh_sd3_5"
SOURCE_SIZE = 1024        # configs/inference/human-lrm-500M.yaml: source_image_res
HEAD_SIZE = 112           # src_head_size
ASPECT = 5.0 / 3          # aspect_standard used by LHM preprocessing


def build_lhm(model_path, device="cuda", dtype=torch.float32):
    from accelerate import PartialState
    PartialState()
    from LHM.models import model_dict
    from LHM.utils.hf_hub import wrap_model_hub
    cls = wrap_model_hub(model_dict[EXP_TYPE])
    model = cls.from_pretrained(model_path)
    return model.to(device=device, dtype=dtype)


def preprocess(rgb, mask):
    """rgb: HxWx3 uint8 (white bg), mask: HxW uint8 0/255 -> (1,3,H,W) float in [0,1].

    Mirrors LHM infer_preprocess_image (bbox x1.1, pad to aspect 5:3, resize to SOURCE_SIZE,
    multiple of 14). Returns the image tensor and the crop box so the same crop can be
    reused for the occluded student input.
    """
    from LHM.runners.infer.human_lrm import get_bbox
    import cv2
    box = get_bbox(mask).get_box()
    return crop_with_box(rgb, box), box


def crop_with_box(rgb, box):
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    rgb = rgb[y0:y1, x0:x1]
    h, w, _ = rgb.shape
    target_w = int(min(w * (h / w) / ASPECT, h))
    if target_w > w:
        p = (target_w - w) // 2
        rgb = np.pad(rgb, ((0, 0), (p, p), (0, 0)), constant_values=255)
    elif target_w < w:
        target_h = int(w * ASPECT)
        p = (target_h - h) // 2
        rgb = np.pad(rgb, ((p, p), (0, 0), (0, 0)), constant_values=255)
    h, w, _ = rgb.shape
    scale = SOURCE_SIZE / h
    nh, nw = SOURCE_SIZE, int(round(w * scale / 14)) * 14
    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0


def head_tensor(crop_u8, bbox):
    """Head crop (LHM crop_face_image + resize to HEAD_SIZE) -> (1,3,112,112) in [0,1]."""
    import cv2
    H, W_ = crop_u8.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W_), min(y1, H)   # 1.65x box can exceed image
    h = cv2.resize(crop_u8[y0:y1, x0:x1], (HEAD_SIZE, HEAD_SIZE), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(h).float().permute(2, 0, 1).unsqueeze(0) / 255.0


def canonical_smplx(betas, device):
    """Zero pose, as in LHM infer_mesh. betas: (n_betas,) array."""
    b = torch.as_tensor(np.asarray(betas), dtype=torch.float32, device=device).unsqueeze(0)
    z = lambda *s: torch.zeros(*s, device=device)
    return dict(betas=b, root_pose=z(1, 1, 3), body_pose=z(1, 1, 21, 3), jaw_pose=z(1, 1, 3),
                leye_pose=z(1, 1, 3), reye_pose=z(1, 1, 3), lhand_pose=z(1, 1, 15, 3),
                rhand_pose=z(1, 1, 15, 3), expr=z(1, 1, 100), trans=z(1, 1, 3))


def _axis_angle_mul(a, b):
    """Compose rotations given as axis-angle (a after b)."""
    from scipy.spatial.transform import Rotation as R
    return (R.from_rotvec(a) * R.from_rotvec(b)).as_rotvec()


def orbit_cameras(n_views=24, dist=3.0, height=512, width=512, focal=700.0, y_offset=0.3,
                  device="cuda"):
    """24 horizontal 360-degree views. LHM keeps the camera at identity (OpenCV) and moves
    the body with root_pose / trans, so each view is a body rotation about its vertical axis.
    Returns per-view root_pose (1,V,3), trans (1,V,3), c2w (1,V,4,4), intr (1,V,4,4), bg (1,V,3).
    """
    flip = np.array([math.pi, 0.0, 0.0])          # SMPL-X y-up -> OpenCV y-down, facing camera
    roots, trans = [], []
    for i in range(n_views):
        yaw = 2 * math.pi * i / n_views
        roots.append(_axis_angle_mul(flip, np.array([0.0, yaw, 0.0])))
        trans.append([0.0, y_offset, dist])
    intr = torch.eye(4)
    intr[0, 0] = intr[1, 1] = focal
    intr[0, 2], intr[1, 2] = width / 2, height / 2
    V = n_views
    return dict(
        root_pose=torch.tensor(np.array(roots), dtype=torch.float32, device=device).unsqueeze(0),
        trans=torch.tensor(trans, dtype=torch.float32, device=device).unsqueeze(0),
        c2w=torch.eye(4, device=device).expand(1, V, 4, 4).contiguous(),
        intr=intr.to(device).expand(1, V, 4, 4).contiguous(),
        bg=torch.ones(1, V, 3, device=device),
        height=height, width=width,
    )


def posed_smplx(canon, cams, view_idx):
    """smplx dict for the given view indices (list), body rotated by the orbit root_pose."""
    V = len(view_idx)
    out = {}
    for k, v in canon.items():
        if k in ("betas", "transform_mat_neutral_pose"):
            out[k] = v
        else:
            out[k] = v.expand(1, V, *v.shape[2:]).contiguous()
    out["root_pose"] = cams["root_pose"][:, view_idx]
    out["trans"] = cams["trans"][:, view_idx]
    return out


def reconstruct(model, image, head, canon):
    """Differentiable LHM forward to canonical Gaussians (no torch.no_grad)."""
    query_points, smplx = model.renderer.get_query_points(dict(canon), device=image.device)
    if getattr(model, "facesr", False):           # LHM applies GFPGAN to the head crop (no grad)
        with torch.no_grad():
            head = model.obtain_facesr(head.unsqueeze(1))[:, 0]
    latent, feats = model.forward_latent_points(image, head, camera=None, query_points=query_points)
    model.renderer.hyper_step(10_000_000)
    gs, qp, smplx = model.renderer.forward_gs(
        gs_hidden_features=latent, query_points=query_points, smplx_data=smplx,
        additional_features={"image_feats": feats, "image": image})
    return gs, qp, smplx


def render(model, gs, qp, smplx, cams, view_idx):
    """Render the given views -> (V,3,H,W) in [0,1]."""
    sm = posed_smplx(smplx, cams, view_idx)
    out = model.renderer.forward_animate_gs(
        gs, qp, sm, cams["c2w"][:, view_idx], cams["intr"][:, view_idx],
        cams["height"], cams["width"], cams["bg"][:, view_idx])
    return out["comp_rgb"][0]


class _OnDevice(torch.nn.Module):
    """Run a frozen module on another GPU and return its output on the caller's device."""

    def __init__(self, inner, device):
        super().__init__()
        self.inner = inner.to(device)
        self.device = device

    def forward(self, x):
        with torch.no_grad():
            out = self.inner(x.to(self.device))
        move = lambda t: t.to(x.device) if torch.is_tensor(t) else t
        return tuple(move(t) for t in out) if isinstance(out, (tuple, list)) else move(out)


def offload_encoders(model, device):
    """Move the frozen image encoders (Sapiens body, DINOv2 head) to `device`. Call after
    model.to(main_device). Encoders are frozen in LORM (paper Fig 3a), so no gradient is lost."""
    model.fine_encoder = _OnDevice(model.fine_encoder, device)
    model.encoder = _OnDevice(model.encoder, device)
    return model
