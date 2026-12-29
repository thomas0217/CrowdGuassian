"""Synthetic multi-person THuman2.1 scenes for CrowdRefiner data (paper §4.1).

Paper: 114 scenes composed from THuman2.1 meshes "in diverse spatial configurations", each rendered
from 126 viewpoints on a hemisphere: GT (scan), coarse (Stage-1 LORM 3DGS) and SMPL-X normal map.
Everything else here is our choice (docs/decisions.md, "Step 3").

Scene frame: y up, metres, ground plane y = 0. Each person p is placed by a rigid map
x_scene = A_p @ x_smplx + b_p applied to the scan (already divided by the fit scale) and to its
SMPL-X fit. For SMPL-X, global_orient rotates about the rest pelvis joint J0, so
    global_orient' = A @ R(global_orient),   transl' = A @ (J0 + transl) + b - J0.
"""
import math
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from crowdgs import thuman as T

# ---------------------------------------------------------------- choices (NOT IN PAPER)
N_PEOPLE = (2, 6)              # people per scene, uniform
AREA_X, AREA_Z = 1.2, 0.9      # placement area half-extent (m)
FOOT_MARGIN = 0.05             # gap between footprints (m)
YAW_JITTER = math.radians(45)  # facing direction around +z (towards the input camera)
INPUT_HW = (1080, 1920)        # input "crowd photo"
INPUT_FOCAL = 2000.0
INPUT_EYE = 1.6                # camera height (m)
INPUT_DIST = 6.5               # start distance; pushed back until everyone is in frame
LOOK_Y = 0.9                   # look-at height
HEMI_ELEV = [math.radians(e) for e in range(0, 61, 10)]   # 7 elevations
HEMI_AZIM = 18                                             # x 18 azimuths = 126 views
HEMI_DIST, HEMI_FOCAL, HEMI_SIZE = 4.0, 600.0, 512   # people ~270 px tall; edge people may be cut


def up_rotation(sid):
    """Rotation taking the scan's up axis to +y (see thuman.world_up)."""
    if int(sid) < 526:
        return np.eye(3)
    return R.from_euler("x", -90, degrees=True).as_matrix()   # (x, y, z) -> (x, z, -y)


def yaw_matrix(phi):
    return R.from_euler("y", phi).as_matrix()


_SMPLX = None


def smplx_layer():
    """SMPL-X as used by the THuman2.1 fits (neutral, no PCA, flat_hand_mean=False)."""
    global _SMPLX
    if _SMPLX is None:
        import smplx
        _SMPLX = smplx.create(T.SMPLX_ROOT, "smplx", gender="neutral", use_pca=False,
                              flat_hand_mean=False, num_betas=10, num_expression_coeffs=10)
    return _SMPLX


def smplx_forward(fit):
    t = lambda k: torch.tensor(np.asarray(fit[k], np.float32)).reshape(1, -1)
    with torch.no_grad():
        o = smplx_layer()(global_orient=t("global_orient"), body_pose=t("body_pose"), betas=t("betas"),
                          left_hand_pose=t("left_hand_pose"), right_hand_pose=t("right_hand_pose"),
                          jaw_pose=t("jaw_pose"), leye_pose=t("leye_pose"), reye_pose=t("reye_pose"),
                          expression=t("expression"), transl=t("transl"))
    return o.vertices[0].numpy(), o.joints[0].numpy()


def rest_pelvis(fit):
    zero = dict(fit)
    for k in ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose",
              "leye_pose", "reye_pose", "transl"):
        zero[k] = np.zeros_like(fit[k])
    return smplx_forward(zero)[1][0]


def transform_fit(fit, A, b):
    out = {k: np.array(v, np.float32) for k, v in fit.items()}
    J0 = rest_pelvis(fit)
    out["global_orient"] = R.from_matrix(A @ R.from_rotvec(fit["global_orient"].reshape(3)).as_matrix()) \
        .as_rotvec().astype(np.float32).reshape(1, 3)
    out["transl"] = (A @ (J0 + fit["transl"].reshape(3)) + b - J0).astype(np.float32).reshape(1, 3)
    return out


def scan_verts(sid):
    from pytorch3d.io import load_obj
    v = load_obj(os.path.join(T.SCAN_ROOT, sid, f"{sid}.obj"), load_textures=False)[0].numpy()
    return v / float(T.load_fit(sid)["scale"].reshape(-1)[0])


# ---------------------------------------------------------------- layout

def layout_scene(pool, rng):
    """Draw people from `pool` (consumed in order) and place them without footprint overlap.
    Returns a list of dicts: sid, A (3x3), b (3,), fit (scene frame)."""
    n_target = int(rng.integers(N_PEOPLE[0], N_PEOPLE[1] + 1))
    people, boxes = [], []
    while len(people) < n_target and pool:
        sid = pool.pop(0)
        fit = T.load_fit(sid)
        Au = up_rotation(sid)
        f = Au @ R.from_rotvec(fit["global_orient"].reshape(3)).apply([0.0, 0.0, 1.0])
        yaw0 = math.atan2(f[0], f[2])                       # current facing, about +y
        A = yaw_matrix(-yaw0 + rng.uniform(-YAW_JITTER, YAW_JITTER)) @ Au
        v = scan_verts(sid) @ A.T
        lo, hi = v.min(0), v.max(0)
        half = (hi - lo)[[0, 2]] / 2 + FOOT_MARGIN / 2
        mid = (hi + lo)[[0, 2]] / 2
        for _ in range(200):
            p = rng.uniform([-AREA_X, -AREA_Z], [AREA_X, AREA_Z])
            if all(np.any(np.abs(p - q) >= h + hq) for q, hq in boxes for h in [half]):
                break
        else:
            continue                                         # no room: skip this person
        boxes.append((p, half))
        b = np.array([p[0] - mid[0], -lo[1], p[1] - mid[1]])
        people.append(dict(sid=sid, A=A, b=b, pos=p, fit=transform_fit(fit, A, b)))
    return people


def look_at_c2w(pos, target, up=(0.0, 1.0, 0.0)):
    """OpenCV camera-to-world (x right, y down, z forward)."""
    pos, target, up = (np.asarray(x, float) for x in (pos, target, up))
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, pos
    return m.astype(np.float32)


def K_matrix(focal, h, w):
    return np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], np.float32)


def scene_center(people):
    pts = np.stack([p["pos"] for p in people])
    return np.array([pts[:, 0].mean(), LOOK_Y, pts[:, 1].mean()])


def input_camera(people, verts_list):
    """Front camera at eye height, pushed back until every person's points project inside."""
    c = scene_center(people)
    K = K_matrix(INPUT_FOCAL, *INPUT_HW)
    h, w = INPUT_HW
    for d in np.arange(INPUT_DIST, 15.0, 0.25):
        c2w = look_at_c2w(c + [0.0, INPUT_EYE - LOOK_Y, d], c)
        w2c = np.linalg.inv(c2w)
        ok = True
        for v in verts_list:
            pc = v @ w2c[:3, :3].T + w2c[:3, 3]
            uv = pc[:, :2] / pc[:, 2:3] * K[0, 0] + K[:2, 2]
            if uv[:, 0].min() < 0 or uv[:, 0].max() >= w or uv[:, 1].min() < 0 or uv[:, 1].max() >= h:
                ok = False
                break
        if ok:
            return c2w, K
    return c2w, K


def hemisphere_cameras(center):
    """126 views: 7 elevations (0-60 deg) x 18 azimuths, looking at the scene center.
    Azimuth 0 = the input camera side (+z)."""
    out = []
    for e in HEMI_ELEV:
        for i in range(HEMI_AZIM):
            a = 2 * math.pi * i / HEMI_AZIM
            off = HEMI_DIST * np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
            out.append(look_at_c2w(center + off, center))
    return np.stack(out), K_matrix(HEMI_FOCAL, HEMI_SIZE, HEMI_SIZE)


# ---------------------------------------------------------------- rendering (pytorch3d)

def _cameras(c2w, K, hw, device):
    from pytorch3d.utils import cameras_from_opencv_projection
    w2c = torch.linalg.inv(torch.as_tensor(c2w, device=device))[None]
    return cameras_from_opencv_projection(w2c[:, :3, :3], w2c[:, :3, 3], torch.as_tensor(K, device=device)[None],
                                          torch.tensor([hw], device=device))


def _raster_settings(hw):
    # Coarse-to-fine binning: ~10x faster than naive (bin_size=0) on 500k-face scans.
    from pytorch3d.renderer import RasterizationSettings
    return RasterizationSettings(image_size=hw, blur_radius=0.0, faces_per_pixel=1,
                                 bin_size=None, max_faces_per_bin=200_000)


def render_textured(mesh, c2w, K, hw, device):
    """Unlit albedo (texture sample, no shading) of one textured mesh ->
    rgb (H,W,3) on white, depth (H,W) with inf = empty."""
    from pytorch3d.renderer import MeshRasterizer
    frag = MeshRasterizer(cameras=_cameras(c2w, K, hw, device), raster_settings=_raster_settings(hw))(mesh)
    hit = frag.pix_to_face[0, ..., 0] >= 0
    rgb = mesh.sample_textures(frag)[0, :, :, 0, :3].clamp(0, 1)
    rgb = torch.where(hit[..., None], rgb, torch.ones_like(rgb))
    z = frag.zbuf[0, ..., 0]
    return rgb, torch.where(hit, z, torch.full_like(z, float("inf")))


def composite(layers):
    """layers: list of (rgb, depth). Nearest surface wins. Returns rgb (white bg), id map (-1 = bg)."""
    rgbs = torch.stack([l[0] for l in layers])
    deps = torch.stack([l[1] for l in layers])
    zmin, idx = deps.min(0)
    hit = torch.isfinite(zmin)
    rgb = torch.gather(rgbs, 0, idx[None, ..., None].expand(1, *idx.shape, 3))[0]
    rgb = torch.where(hit[..., None], rgb, torch.ones_like(rgb))
    return rgb, torch.where(hit, idx, torch.full_like(idx, -1))


def render_normals(verts_list, faces, c2w, K, hw, device):
    """SMPL-X normal map in OpenCV camera coordinates, encoded as (n * (1,-1,-1) + 1) / 2 so a
    surface facing the camera is (0.5, 0.5, 1) (OpenGL-style). Background black."""
    from pytorch3d.ops import interpolate_face_attributes
    from pytorch3d.renderer import MeshRasterizer
    from pytorch3d.structures import Meshes, join_meshes_as_scene
    f = torch.as_tensor(faces.astype(np.int64), device=device)
    mesh = join_meshes_as_scene(Meshes([torch.as_tensor(v, dtype=torch.float32, device=device) for v in verts_list],
                                       [f] * len(verts_list)))
    cams = _cameras(c2w, K, hw, device)
    frag = MeshRasterizer(cameras=cams, raster_settings=_raster_settings(hw))(mesh)
    vn = mesh.verts_normals_packed()[mesh.faces_packed()]                 # (F,3,3)
    n = interpolate_face_attributes(frag.pix_to_face, frag.bary_coords, vn)[0, :, :, 0]
    n = torch.nn.functional.normalize(n, dim=-1)
    w2c = torch.linalg.inv(torch.as_tensor(c2w, device=device))
    n = n @ w2c[:3, :3].T
    img = (n * torch.tensor([1.0, -1.0, -1.0], device=device) + 1) / 2
    return torch.where((frag.pix_to_face[0, ..., 0] >= 0)[..., None], img, torch.zeros_like(img))
