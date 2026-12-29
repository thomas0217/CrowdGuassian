"""Single-person evaluation on THuman2.1 (paper Table 1 / Table 2, Supp F-G).

Two stages (lhm env, cwd third_party/LHM, TORCHDYNAMO_DISABLE=1):

  gt   Render the GT once per eval subject and draw the eval occlusion masks.
       -> <root>/gt/<sid>.npz
         rgb (24,512,512,3) u8, alpha (24,512,512) u8   24-view horizontal orbit (Supp F)
         in_rgb (1024,1024,3) u8, in_alpha (1024,1024) u8  input view = orbit view 0, 2x res
         c2w (24,4,4), K (3,3)                             OpenCV, SMPL-X frame (scan / scale)
         mask_<setting> (1024,1024) u8, plus kind/ratio for each setting
       settings: t1 (Table 1: random kind, ratio ~ U(0.2, 0.6)), r20 / r40 / r60 (Table 2).

  run  Reconstruct each subject from the occluded input with LHM (or LHM + a LoRA checkpoint),
       pose it with the GT SMPL-X fit, render the same 24 views, and score them.
       -> <out>/scores.jsonl (one line per subject), <out>/summary.json, <out>/vis/*.png

Choices not in the paper are listed in docs/decisions.md (Step 1).

  python ../../scripts/eval_thuman.py gt  --limit 5
  python ../../scripts/eval_thuman.py run --setting t1 --out /var/tmp/thomas/eval/lhm_t1
  python ../../scripts/eval_thuman.py run --setting t1 --lora /var/tmp/thomas/lorm_runs/A_P1_V24/lora_02000.pt \
      --out /var/tmp/thomas/eval/A_P1_V24_t1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from crowdgs import thuman as T  # noqa: E402

ROOT = "/var/tmp/thomas/thuman_eval"
N_VIEWS, SIZE, FOCAL, DIST = 24, 512, 700.0, 3.0
IN_SIZE = 1024                       # input view rendered at 2x (same FOV) for LHM's 1024 crop
SETTINGS = {"t1": None, "r20": 0.2, "r40": 0.4, "r60": 0.6}
T1_RANGE = (0.2, 0.6)                # NOT IN PAPER: Table 1 ratio range


def subject_ids(a):
    if not os.path.exists(T.SPLIT_PATH):
        json.dump(T.make_split(), open(T.SPLIT_PATH, "w"), indent=1)
    ids = T.load_split()["eval"]
    if getattr(a, "ids", ""):
        ids = a.ids.split(",")
    return ids[: a.limit] if a.limit else ids


# ------------------------------------------------------------------ stage 1: GT

def draw_masks(alpha, sid, seed):
    """Eval masks on the input view. Deterministic per subject."""
    from crowdgs.occlusion import sample_eval_mask
    rng = np.random.default_rng([seed, int(sid)])
    out = {}
    for name, ratio in SETTINGS.items():
        if ratio is None:
            ratio = float(rng.uniform(*T1_RANGE))
        kinds = ["rect", "bezier"]
        first = kinds[int(rng.integers(2))]
        for kind in [first] + [k for k in kinds if k != first]:   # fall back to the other kind
            try:
                m, r = sample_eval_mask(alpha > 0, ratio, kind, rng=rng)
                break
            except RuntimeError:
                m = None
        if m is None:
            raise RuntimeError(f"{sid}: no mask for {name}")
        out[f"mask_{name}"] = m.astype(np.uint8)
        out[f"kind_{name}"] = np.array(kind)
        out[f"ratio_{name}"] = np.float32(r)
        out[f"target_{name}"] = np.float32(ratio)
    return out


def stage_gt(a):
    dev = a.device
    os.makedirs(os.path.join(a.root, "gt"), exist_ok=True)
    ids = subject_ids(a)[a.shard::a.n_shards]
    t0 = time.time()
    for i, sid in enumerate(ids):
        path = os.path.join(a.root, "gt", sid + ".npz")
        if os.path.exists(path):
            continue
        mesh, fit = T.load_scan(sid, dev)
        v = mesh.verts_packed()
        center = ((v.min(0).values + v.max(0).values) / 2).cpu().numpy()
        up = T.world_up(sid)
        c2w = T.orbit_c2w(center, T.front_dir(fit, up), up, N_VIEWS, DIST)
        K = T.intrinsics(SIZE, FOCAL)
        with torch.no_grad():
            rgb, alpha = T.render_mesh(mesh, c2w, K, SIZE, dev)
            in_rgb, in_alpha = T.render_mesh(mesh, c2w[:1], T.intrinsics(IN_SIZE, FOCAL * IN_SIZE / SIZE),
                                             IN_SIZE, dev)
        u8 = lambda x: (x.cpu().numpy() * 255).round().astype(np.uint8)
        in_alpha = u8(in_alpha[0])
        np.savez_compressed(path, rgb=u8(rgb), alpha=u8(alpha), in_rgb=u8(in_rgb[0]), in_alpha=in_alpha,
                            c2w=c2w, K=K, center=center, **draw_masks(in_alpha, sid, a.seed))
        del mesh
        if i % 20 == 0:
            print(f"[gt {i}/{len(ids)}] {time.time() - t0:.0f}s", flush=True)
    print("gt done", flush=True)


# ------------------------------------------------------------------ stage 2: reconstruct + score

def load_model(a):
    from crowdgs import lhm_wrap as W
    model = W.build_lhm(a.model, device="cpu")
    for name in ("encoder", "fine_encoder"):            # same precision as LORM prep / training
        getattr(model, name).to(torch.bfloat16)
    model.to(a.device)
    if a.encoder_device:
        W.offload_encoders(model, a.encoder_device)
    model.eval()
    model.requires_grad_(False)
    if a.lora:
        from peft import LoraConfig, inject_adapter_in_model
        sd = torch.load(a.lora, map_location="cpu")
        args = json.load(open(os.path.join(os.path.dirname(a.lora), "args.json")))
        pre = "transformer."
        targets = sorted({k[len(pre):].split(".lora_")[0] for k in sd})
        cfg = LoraConfig(r=args["rank"], lora_alpha=args["alpha"], target_modules=targets, lora_dropout=0.0)
        model.transformer = inject_adapter_in_model(cfg, model.transformer)
        missing = set(sd) - {n for n, _ in model.named_parameters()}
        assert not missing, f"LoRA keys not in model: {list(missing)[:3]}"
        model.load_state_dict(sd, strict=False)
        model.to(a.device)
        print(f"loaded LoRA {a.lora}: {len(targets)} layers", flush=True)
    return model


def person_mask(alpha):
    """Largest connected component (0/255). THuman scans carry small floating specks that
    would otherwise enlarge LHM's crop box."""
    import cv2
    m = (alpha > 127).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:
        m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return m * 255


def render_views(model, gs, qp, sm, pose, c2w, K, dev, chunk=8):
    """Render the GT orbit views of the posed avatar -> rgb (V,H,W,3), alpha (V,H,W) in [0,1]."""
    intr = torch.eye(4, device=dev)
    intr[:3, :3] = torch.as_tensor(K, device=dev)
    rgbs, alphas = [], []
    for s in range(0, len(c2w), chunk):
        idx = slice(s, s + chunk)
        n = len(c2w[idx])
        smv = {k: v for k, v in sm.items() if k in ("betas", "transform_mat_neutral_pose")}
        smv.update({k: v[:, idx] for k, v in pose.items()})
        out = model.renderer.forward_animate_gs(
            gs, qp, smv, torch.as_tensor(c2w[idx], device=dev)[None], intr.expand(1, n, 4, 4),
            SIZE, SIZE, torch.ones(1, n, 3, device=dev))
        rgbs.append(out["comp_rgb"][0].float().clamp(0, 1).permute(0, 2, 3, 1))
        m = out["comp_mask"][0].float()
        alphas.append((m if m.dim() == 3 else m.squeeze(1) if m.shape[1] == 1 else m[..., 0]).clamp(0, 1))
    return torch.cat(rgbs), torch.cat(alphas)


HMR_PAD = 0.2      # LHM PoseEstimator pads 20% before resizing to 896


def hmr_estimate(mhmr, rgb, K_in, dev):
    """multiHMR (LHM's pose estimator, 896_L) on the (occluded) input view, with the TRUE intrinsics.
    Returns the SMPL-X params of the detected person in the input camera frame (OpenCV), in the
    standard SMPL-X convention (v = R(v0 - J0) + J0 + t), or None if not exactly one person."""
    import torch.nn.functional as F
    H, W = rgb.shape[:2]
    ph, pw = round((1 + HMR_PAD) * H), round((1 + HMR_PAD) * W)
    pad = np.zeros((ph, pw, 3), np.uint8)
    oy, ox = (ph - H) // 2, (pw - W) // 2
    pad[oy:oy + H, ox:ox + W] = rgb
    x = torch.as_tensor(pad, device=dev).permute(2, 0, 1)[None].float()
    sc = min(896 / pw, 896 / ph)
    x = F.interpolate(x, scale_factor=sc, mode="bilinear")
    h, w = x.shape[-2:]
    pl, pt = (896 - w) // 2, (896 - h) // 2
    x = F.pad(x, (pl, 896 - w - pl, pt, 896 - h - pt))
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    x = (x / 255 - mean) / std
    K = torch.eye(3, device=dev)[None]
    K[0, 0, 0] = K_in[0, 0] * sc
    K[0, 1, 1] = K_in[1, 1] * sc
    K[0, 0, 2] = (K_in[0, 2] + ox) * sc + pl
    K[0, 1, 2] = (K_in[1, 2] + oy) * sc + pt
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        hs = mhmr(x, is_training=False, nms_kernel_size=3, det_thresh=0.3, K=K, idx=None, max_dist=None)
    if len(hs) == 0:
        return None, "no human"
    if len(hs) > 1:                                  # keep the largest person (most 2D joints spread)
        hs = sorted(hs, key=lambda d: -float((d["j2d"].max(0).values - d["j2d"].min(0).values).prod()))
    hm = hs[0]
    rot = hm["rotvec"].float().cpu().numpy().reshape(53, 3)
    return dict(rotvec=rot, betas=hm["shape"].float().cpu().numpy().reshape(-1)[:10],
                expr=hm["expression"].float().cpu().numpy().reshape(-1),
                transl=hm["transl_pelvis"].float().cpu().numpy().reshape(3),
                v3d=hm["v3d"].float().cpu().numpy(), n_det=len(hs)), "ok"


_FLAT = None


def flat_smplx():
    """SMPL-X as used by multiHMR and LHM: neutral, no PCA, flat_hand_mean=True."""
    global _FLAT
    if _FLAT is None:
        import smplx
        _FLAT = smplx.create(T.SMPLX_ROOT, "smplx", gender="neutral", use_pca=False, flat_hand_mean=True,
                             num_betas=10)
    return _FLAT


def rest_pelvis_flat(betas):
    with torch.no_grad():
        return flat_smplx()(betas=torch.tensor(betas, dtype=torch.float32)[None]).joints[0, 0].numpy()


def hmr_pose_dict(est, c2w0, mode, fit, n_views, dev, expr_dim=100, check=False):
    """Estimated params (input camera frame) -> LHM pose dict in the GT world frame.
    mode hmr_full: estimated translation (depth error included).
    mode hmr_pose: pelvis moved onto the GT pelvis; orientation, body, hands, shape estimated."""
    from scipy.spatial.transform import Rotation as Rot
    rot, b = est["rotvec"], est["betas"]
    J0 = rest_pelvis_flat(b)
    if check:                                        # standard-convention forward == multiHMR v3d ?
        tt = lambda v: torch.tensor(np.asarray(v, np.float32)).reshape(1, -1)
        with torch.no_grad():
            v = flat_smplx()(betas=tt(b), global_orient=tt(rot[0]), body_pose=tt(rot[1:22]),
                             left_hand_pose=tt(rot[22:37]), right_hand_pose=tt(rot[37:52]),
                             jaw_pose=tt(rot[52]), expression=tt(est["expr"][:10]), transl=tt(est["transl"])).vertices[0].numpy()
        print("hmr convention check: max |v - v3d| =", float(np.abs(v - est["v3d"]).max()), flush=True)
    A, bb = c2w0[:3, :3], c2w0[:3, 3]
    go = Rot.from_matrix(A @ Rot.from_rotvec(rot[0]).as_matrix()).as_rotvec()
    tw = A @ (J0 + est["transl"]) + bb - J0
    from crowdgs.scenes import rest_pelvis
    gt_pelvis = rest_pelvis(fit) + np.asarray(fit["transl"], np.float32).reshape(3)
    if check:
        d = J0 + tw - gt_pelvis
        print("hmr pelvis error (world, m):", np.round(d, 3), "| along input view axis:",
              round(float(d @ A[:, 2]), 3), flush=True)
    if mode == "hmr_pose":
        tw = gt_pelvis - J0
    t = lambda x, *shape: torch.as_tensor(np.asarray(x, np.float32).reshape(*shape), device=dev) \
        .expand(1, n_views, *shape).contiguous()
    expr = np.zeros(expr_dim, np.float32)
    expr[:len(est["expr"])] = est["expr"]
    z = np.zeros(3, np.float32)
    return dict(root_pose=t(go, 3), trans=t(tw, 3), body_pose=t(rot[1:22], 21, 3), jaw_pose=t(rot[52], 3),
                leye_pose=t(z, 3), reye_pose=t(z, 3), lhand_pose=t(rot[22:37], 15, 3),
                rhand_pose=t(rot[37:52], 15, 3), expr=t(expr, expr_dim))


def stage_run(a):
    from PIL import Image
    from crowdgs import lhm_wrap as W
    from crowdgs.metrics import LPIPS, psnr, ssim
    from crowdgs.occlusion import apply_occlusion
    from LHM.utils.face_detector import FaceDetector
    dev = a.device
    torch.cuda.set_device(dev)
    os.makedirs(os.path.join(a.out, "vis"), exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    face = FaceDetector("./pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd", device=dev)
    model = load_model(a)
    lp = LPIPS("vgg", device=dev)
    mhmr = None
    if a.pose != "gt":
        from engine.pose_estimation.pose_estimator import PoseEstimator
        mhmr = PoseEstimator("./pretrained_models/human_model_files/", device=dev).mhmr_model

    done = set()
    sp = os.path.join(a.out, "scores.jsonl")
    if os.path.exists(sp):
        done = {json.loads(l)["sid"] for l in open(sp)}
    log = open(sp, "a")
    ids = subject_ids(a)
    t0 = time.time()
    for i, sid in enumerate(ids):
        if sid in done:
            continue
        g = np.load(os.path.join(a.root, "gt", sid + ".npz"))
        fit = T.load_fit(sid)
        occ = g[f"mask_{a.setting}"] if a.setting != "clean" else np.zeros_like(g["in_alpha"])
        rgb_in = apply_occlusion(g["in_rgb"], occ, fill=255)
        # P1 crop: box from the full (unoccluded) person mask, as in LORM training.
        pm = person_mask(g["in_alpha"])
        crop, _ = W.preprocess(rgb_in, pm)
        clean, _ = W.preprocess(g["in_rgb"], pm)
        crop_u8 = (crop[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        clean_u8 = (clean[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        # Head bbox from the clean crop (as in LORM training); the head pixels come from the occluded crop.
        try:
            hb = [int(v) for v in face(torch.from_numpy(clean_u8).permute(2, 0, 1))]
        except Exception as e:
            log.write(json.dumps(dict(sid=sid, skipped=f"face: {e}")) + "\n"); log.flush()
            continue
        head = W.head_tensor(crop_u8, hb).to(dev)
        betas = fit["betas"].reshape(-1)
        if a.pose != "gt":                               # estimated SMPL-X from the occluded input
            est, msg = hmr_estimate(mhmr, rgb_in, np.asarray(T.intrinsics(IN_SIZE, FOCAL * IN_SIZE / SIZE)), dev)
            if est is None:
                log.write(json.dumps(dict(sid=sid, skipped=f"hmr: {msg}")) + "\n"); log.flush()
                continue
            betas = est["betas"]
        canon = W.canonical_smplx(betas, dev)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gs, qp, sm = W.reconstruct(model, crop.to(dev), head, canon)
            if a.pose == "gt":
                pose = T.lhm_pose_from_fit(fit, N_VIEWS, dev)
            else:
                pose = hmr_pose_dict(est, np.asarray(g["c2w"][0]), a.pose, fit, N_VIEWS, dev, check=(i < 2))
            pred, pa = render_views(model, gs, qp, sm, pose, g["c2w"], g["K"], dev)
        pred = pred.cpu().numpy()
        pa = pa.cpu().numpy()
        gt = g["rgb"].astype(np.float64) / 255
        ga = g["alpha"] > 127
        rec = dict(sid=sid, setting=a.setting, ratio=float(g[f"ratio_{a.setting}"]) if a.setting != "clean" else 0.0,
                   psnr=[], psnr_fg=[], ssim=[], lpips=[], iou=[])
        for v in range(N_VIEWS):
            rec["psnr"].append(psnr(pred[v], gt[v]))
            rec["psnr_fg"].append(psnr(pred[v], gt[v], ga[v] | (pa[v] > 0.5)))
            rec["ssim"].append(ssim(pred[v], gt[v]))
            rec["lpips"].append(lp(pred[v], gt[v]))
            u = (ga[v] | (pa[v] > 0.5)).sum()
            rec["iou"].append(float((ga[v] & (pa[v] > 0.5)).sum() / max(u, 1)))
        log.write(json.dumps(rec) + "\n"); log.flush()
        if i < a.vis:
            sel = list(range(0, N_VIEWS, 3))
            top = np.concatenate([gt[v] for v in sel], 1)
            bot = np.concatenate([pred[v] for v in sel], 1)
            Image.fromarray((np.concatenate([top, bot], 0) * 255).round().astype(np.uint8)).save(
                os.path.join(a.out, "vis", f"{sid}.png"))
            Image.fromarray(crop_u8).save(os.path.join(a.out, "vis", f"{sid}_input.png"))
        if i % 10 == 0:
            print(f"[{a.setting} {i}/{len(ids)}] {time.time() - t0:.0f}s psnr {np.mean(rec['psnr']):.2f} "
                  f"iou {np.mean(rec['iou']):.3f}", flush=True)
    log.close()
    summarize(a.out)


def summarize(out):
    recs = [json.loads(l) for l in open(os.path.join(out, "scores.jsonl"))]
    ok = [r for r in recs if "psnr" in r]
    s = dict(n=len(ok), skipped=len(recs) - len(ok))
    for k in ("psnr", "psnr_fg", "ssim", "lpips", "iou"):
        per_subj = np.array([np.mean(r[k]) for r in ok])        # mean over 24 views, then subjects
        s[k] = float(per_subj.mean())
        s[k + "_novel"] = float(np.mean([np.mean(r[k][1:]) for r in ok]))   # excluding the input view
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gt", "run", "summary"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--encoder_device", default="")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "..", "checkpoints", "LHM-500M-HF"))
    ap.add_argument("--lora", default="")
    ap.add_argument("--setting", default="t1", choices=list(SETTINGS) + ["clean"])
    ap.add_argument("--out", default="")
    ap.add_argument("--vis", type=int, default=10)
    ap.add_argument("--pose", default="gt", choices=["gt", "hmr_pose", "hmr_full"],
                    help="SMPL-X used to pose the avatar: GT fit, or multiHMR on the occluded input")
    ap.add_argument("--ids", default="", help="comma-separated subject ids (default: eval split)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    a.model = os.path.abspath(a.model)
    if a.stage == "gt":
        stage_gt(a)
    elif a.stage == "run":
        assert a.out
        stage_run(a)
    else:
        summarize(a.out)


if __name__ == "__main__":
    main()
