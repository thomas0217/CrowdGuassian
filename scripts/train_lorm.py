"""Train LORM: LoRA on LHM's MBHT transformer by teacher-student self-distillation (paper §3.2, Eq 4).

Paper (Supp F): LoRA rank 32 on the transformer only, everything else frozen, AdamW lr 1e-4,
~2000 iterations, 24 horizontal 360-degree views. Teacher renders R_clean are precomputed by
scripts/lorm_prep.py; the student sees the same crop with a Supp-A occlusion mask (white fill).

Ours (not in paper, see docs/decisions.md): DeepFashion-MultiModal data, canonical zero pose,
shared betas, 8 random views per step, lambda_rgb = lambda_ssim = 1, LoRA alpha 32 on attention
+ feed-forward linears, bf16 autocast with frozen encoders in bf16.

Run (lhm env, cwd third_party/LHM):
  TORCHDYNAMO_DISABLE=1 python ../../scripts/train_lorm.py --out /var/tmp/thomas/lorm_runs/r1
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from crowdgs import lhm_wrap as W  # noqa: E402
from crowdgs.occlusion import apply_occlusion, sample_training_mask  # noqa: E402

ATTN = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"]
FF = ["ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj", "ff_context.net.2"]


def lora_targets(transformer, scope):
    """A = every nn.Linear in the MBHT transformer (paper: "LoRA ... into the transformer");
    B = attention projections only; C = attention + feed-forward (no adaLN modulation)."""
    names = [n for n, m in transformer.named_modules() if isinstance(m, torch.nn.Linear)]
    if scope == "A":
        return names
    keep = ATTN if scope == "B" else ATTN + FF
    return [n for n in names if any(n.endswith(k) for k in keep)]


def ssim(a, b):
    import kornia
    return kornia.metrics.ssim(a, b, window_size=11).mean()


class Data:
    def __init__(self, root):
        self.root = root
        self.stems = sorted(f[:-4] for f in os.listdir(os.path.join(root, "teacher"))
                            if os.path.exists(os.path.join(root, "kp", f[:-4] + ".npy")))

    def load(self, stem):
        r = self.root
        crop = np.array(Image.open(os.path.join(r, "crops", stem + ".png")).convert("RGB"))
        meta = np.load(os.path.join(r, "meta", stem + ".npz"))
        kp = np.load(os.path.join(r, "kp", stem + ".npy"))
        teacher = np.load(os.path.join(r, "teacher", stem + ".npy"), mmap_mode="r")
        return crop, meta, kp, teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/var/tmp/thomas/dfmm_lorm")
    ap.add_argument("--model", default=os.path.join(W.LHM_ROOT, "..", "..", "checkpoints", "LHM-500M-HF"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lora_scope", choices=["A", "B", "C"], default="A")
    ap.add_argument("--views", type=int, default=24, help="views per step (paper: 24)")
    ap.add_argument("--view_chunk", type=int, default=8, help="render/backward this many views at a time")
    ap.add_argument("--ff_chunk", type=int, default=4096)
    ap.add_argument("--lam_rgb", type=float, default=1.0)
    ap.add_argument("--lam_ssim", type=float, default=1.0)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--encoder_device", default="", help="put frozen Sapiens/DINOv2 on this GPU")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = a.device
    torch.cuda.set_device(dev)

    model = W.build_lhm(a.model, device="cpu")
    for name in ("encoder", "fine_encoder"):
        getattr(model, name).to(torch.bfloat16)
    model.to(dev)
    if a.encoder_device:
        W.offload_encoders(model, a.encoder_device)
    model.eval()                      # frozen parts in eval mode; LoRA has no dropout
    model.requires_grad_(False)
    # Gradient checkpointing in the MBHT transformer (LHM's own code path; active only in train
    # mode). Recomputes activations in backward; does not change the math.
    model.transformer.gradient_checkpointing = True
    # Chunk the feed-forward over tokens (diffusers mechanism kept in LHM's blocks); same math.
    # diffusers requires the token count to be divisible by the chunk size; LHM's branches have
    # 10000 and 1024 tokens, so use torch.split, which allows a smaller last chunk.
    import LHM.models.transformer_dit as tdit
    tdit._chunked_feed_forward = lambda ff, h, dim, size: torch.cat(
        [ff(c) for c in h.split(size, dim=dim)], dim=dim)
    n_chunked = 0
    for m in model.transformer.modules():
        if hasattr(m, "_chunk_size") and hasattr(m, "_chunk_dim"):
            m._chunk_size, m._chunk_dim = a.ff_chunk, 1
            n_chunked += 1
    print(f"feed-forward chunking ({a.ff_chunk} tokens) on {n_chunked} blocks", flush=True)
    model.transformer.train()
    drop = [m.p for m in model.transformer.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    assert not drop, f"transformer has active dropout {drop}"
    from peft import LoraConfig, inject_adapter_in_model
    targets = lora_targets(model.transformer, a.lora_scope)
    print(f"LoRA scope {a.lora_scope}: {len(targets)} linear layers", flush=True)
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, target_modules=targets, lora_dropout=0.0)
    model.transformer = inject_adapter_in_model(cfg, model.transformer)
    lora = {n: p for n, p in model.named_parameters() if "lora_" in n}
    for p in lora.values():
        p.requires_grad_(True)
    print(f"LoRA params: {sum(p.numel() for p in lora.values()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(lora.values(), lr=a.lr)

    data = Data(a.data)
    print(f"training images: {len(data.stems)}", flush=True)
    cams = W.orbit_cameras(device=dev)
    rng = np.random.default_rng(a.seed)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time()
    for it in range(1, a.iters + 1):
        stem = data.stems[rng.integers(len(data.stems))]
        crop, meta, kp, teacher = data.load(stem)
        occ = sample_training_mask(crop.shape[:2], kp if len(kp) else None, rng=rng)
        occ_crop = apply_occlusion(crop, occ.mask, fill=255)
        img = torch.from_numpy(occ_crop).float().permute(2, 0, 1).unsqueeze(0).div(255).to(dev)
        head = W.head_tensor(occ_crop, meta["head_bbox"]).to(dev)
        canon = W.canonical_smplx(meta["betas"], dev)
        vidx = sorted(rng.choice(24, size=a.views, replace=False).tolist())

        # Reconstruct once, then render/backward the views in chunks. Each chunk's loss is
        # weighted by its share of views, so the summed gradient equals the 24-view Eq 4 average.
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gs, qp, sm = W.reconstruct(model, img, head, canon)
        chunks = [vidx[i:i + a.view_chunk] for i in range(0, len(vidx), a.view_chunk)]
        l_rgb_sum = l_ssim_sum = 0.0
        for ci, ch in enumerate(chunks):
            target = torch.from_numpy(np.ascontiguousarray(teacher[ch])).to(dev).permute(0, 3, 1, 2).float() / 255
            pred = W.render(model, gs, qp, sm, cams, ch).float()
            l_rgb = torch.mean((pred - target) ** 2)
            l_ssim = 1 - ssim(pred, target)
            w = len(ch) / len(vidx)
            (w * (a.lam_rgb * l_rgb + a.lam_ssim * l_ssim)).backward(retain_graph=ci < len(chunks) - 1)
            l_rgb_sum += w * l_rgb.item()
            l_ssim_sum += w * l_ssim.item()
        opt.step()
        loss = a.lam_rgb * l_rgb_sum + a.lam_ssim * l_ssim_sum

        if it % a.log_every == 0 or it == 1:
            rec = dict(it=it, loss=loss, l_rgb=l_rgb_sum, l_ssim=l_ssim_sum,
                       occ=float(occ.mask.mean()), sec=time.time() - t0,
                       mem_gb=torch.cuda.max_memory_allocated(dev) / 2**30)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if it % a.save_every == 0 or it == a.iters:
            torch.save({n: p.detach().cpu() for n, p in lora.items()},
                       os.path.join(a.out, f"lora_{it:05d}.pt"))
            import torchvision
            grid = torch.cat([target[:4], pred[:4].detach().clamp(0, 1)])
            torchvision.utils.save_image(grid, os.path.join(a.out, f"preview_{it:05d}.png"), nrow=4)
            Image.fromarray(occ_crop).save(os.path.join(a.out, f"preview_{it:05d}_input.png"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
