"""CrowdRefiner training (CrowdGaussian §3.3 + Supp F), built on Difix3D (nv-tlabs/Difix3D @ c76edc5).

Paper facts (arXiv 2603.17779):
  - SD-Turbo, single step, tau = 200 (Difix uses timestep 199).
  - VAE decoder LoRA rank 4, VAE encoder frozen. UNet: trained as in Difix by default; --freeze_unet
    trains only decoder LoRA + skip convs + PoseNet.
  - SMPL normal map encoded by a lightweight pose encoder ("PoseNet") and injected into the UNet.
  - Loss = L2 + LPIPS + SSIM + Gram (weights not given -> all 1, Difix defaults).
  - ~10k steps, batch 2, AdamW lr 2e-5. SCL: replace the input with R_gt at prob rho = 0.2.
Our choices (not in the paper, see docs/experiments.md):
  - PoseNet = small conv net 512->64, 320 ch, zero-init last conv, added to unet.conv_in output.
  - batch 1 x grad-accum 2; AdamW (foreach=False; --optim adamw8bit for GPUs with <15 GB free); UNet + VAE-decoder up_block gradient checkpointing (memory).

Usage:
  python scripts/train_refiner.py --out /var/tmp/thomas/refiner_runs/full [--no_normal] [--rho 0]
  python scripts/train_refiner.py --out ... --eval_only --ckpt .../ckpt_10000.pt   # full test-set eval
"""
import argparse, json, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from PIL import Image

DIFIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "Difix3D", "src")
sys.path.insert(0, DIFIX)
from model import Difix  # noqa: E402
from loss import gram_loss  # noqa: E402

DATA = "/var/tmp/thomas/refiner_data"
N_VIEWS = 126
TRAIN_SCENES = list(range(0, 91))     # paper: 91 train / 23 test
TEST_SCENES = list(range(91, 114))


# ---------------------------------------------------------------- data
def load_rgb(path):
    a = np.asarray(Image.open(path)).astype(np.float32) / 255.0
    if a.shape[-1] == 4:                       # composite on white (same bg as coarse render)
        a = a[..., :3] * a[..., 3:] + (1.0 - a[..., 3:])
    return torch.from_numpy(a[..., :3]).permute(2, 0, 1) * 2 - 1   # [-1, 1]


class Pairs(torch.utils.data.Dataset):
    def __init__(self, scenes, views=range(N_VIEWS)):
        self.items = [(s, v) for s in scenes for v in views]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        s, v = self.items[i]
        d = os.path.join(DATA, f"scene_{s:03d}")
        return dict(coarse=load_rgb(f"{d}/coarse/{v:03d}.png"), gt=load_rgb(f"{d}/gt/{v:03d}.png"),
                    normal=load_rgb(f"{d}/normal/{v:03d}.png"), scene=s, view=v)


# ---------------------------------------------------------------- model
class PoseNet(nn.Module):
    """Normal map (3x512x512) -> 320x64x64 residual for unet.conv_in. Last conv zero-init (starts as identity)."""

    def __init__(self, out_ch=320):
        super().__init__()
        ch = [16, 32, 64, 128]
        layers, c = [nn.Conv2d(3, ch[0], 3, padding=1), nn.SiLU()], ch[0]
        for n in ch[1:]:
            layers += [nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, n, 3, padding=1, stride=2), nn.SiLU()]
            c = n
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(c, out_ch, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.body(x))


class ConstEnc(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.register_buffer("enc", enc, persistent=False)

    def forward(self, tokens):
        return (self.enc.expand(tokens.shape[0], -1, -1),)


class CrowdRefiner(nn.Module):
    def __init__(self, use_normal=True, ckpt=True, freeze_unet=False):
        super().__init__()
        self.net = Difix(lora_rank_vae=4, timestep=199)
        self.net.set_train()
        self.freeze_unet = freeze_unet
        if freeze_unet:                                     # paper: train decoder LoRA + PoseNet only
            self.net.unet.requires_grad_(False)
        self.net.unet.enable_xformers_memory_efficient_attention()
        self.net.text_encoder.to(torch.bfloat16)           # frozen parts in bf16 (memory)
        self.net.vae.encoder.to(torch.bfloat16)
        if ckpt:
            self.net.unet.enable_gradient_checkpointing()
            for ub in self.net.vae.decoder.up_blocks:      # Difix's custom decoder has no checkpointing
                f = ub.forward
                ub.forward = (lambda f: (lambda *a, **k: cp.checkpoint(f, *a, use_reentrant=False, **k)))(f)
        self.use_normal = use_normal
        self.posenet = PoseNet().cuda() if use_normal else None
        self._pose = None
        if use_normal:
            self.net.unet.conv_in.register_forward_hook(lambda m, i, o: o + self._pose.to(o.dtype))
        tok = self.net.tokenizer("remove degradation", max_length=self.net.tokenizer.model_max_length,
                                 padding="max_length", truncation=True, return_tensors="pt").input_ids
        self.register_buffer("tok", tok.cuda(), persistent=False)
        with torch.no_grad():                               # prompt is fixed -> cache its embedding, drop CLIP (memory)
            enc = self.net.text_encoder(self.tok)[0].to(torch.bfloat16)
        del self.net.text_encoder
        self.net.text_encoder = ConstEnc(enc)
        torch.cuda.empty_cache()

    def trainable(self):
        ps = [p for p in self.net.unet.parameters() if p.requires_grad]
        ps += [p for p in self.net.vae.parameters() if p.requires_grad]
        if self.posenet is not None:
            ps += list(self.posenet.parameters())
        return ps

    def forward(self, x, normal=None):
        if self.use_normal:
            self._pose = self.posenet(normal)
        out = self.net(x[:, None], prompt_tokens=self.tok.repeat(x.shape[0], 1))[:, 0]
        self._pose = None
        return out

    def state(self):
        vae = {k: v for k, v in self.net.vae.state_dict().items() if "lora" in k or "skip" in k}
        sd = dict(vae=vae, rank_vae=4, vae_lora_target_modules=self.net.target_modules_vae)
        if not self.freeze_unet:                            # frozen UNet = SD-Turbo weights, not saved
            sd["unet"] = self.net.unet.state_dict()
        if self.posenet is not None:
            sd["posenet"] = self.posenet.state_dict()
        return sd

    def load(self, sd):
        if "unet" in sd:
            self.net.unet.load_state_dict(sd["unet"])
        missing = self.net.vae.load_state_dict(sd["vae"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        if self.posenet is not None:
            self.posenet.load_state_dict(sd["posenet"])


# ---------------------------------------------------------------- losses / metrics
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def ssim(a, b):
    """a, b in [0,1], (B,3,H,W). Gaussian 11x11, sigma 1.5 (standard)."""
    import kornia
    return kornia.metrics.ssim(a, b, 11).mean()


def psnr(a, b):
    return (-10 * torch.log10(F.mse_loss(a, b))).item()


# ---------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, lp, items, bs=1):
    model.eval()
    ds = Pairs([])
    ds.items = items
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=4)
    m = {k: [] for k in ["psnr", "ssim", "lpips", "psnr_in", "ssim_in", "lpips_in"]}
    for b in dl:
        x, y, n = b["coarse"].cuda(), b["gt"].cuda(), b["normal"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x, n).float()
        for i in range(x.shape[0]):
            for pre, img in (("", p[i:i + 1]), ("_in", x[i:i + 1])):
                a, g = img * 0.5 + 0.5, y[i:i + 1] * 0.5 + 0.5
                m["psnr" + pre].append(psnr(a, g))
                m["ssim" + pre].append(ssim(a, g).item())
                m["lpips" + pre].append(lp(img, y[i:i + 1]).item())
    model.train()
    return {k: float(np.mean(v)) for k, v in m.items()}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=10000)        # optimizer steps
    ap.add_argument("--accum", type=int, default=2)            # batch 1 x accum 2 = paper batch 2
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=500)         # Difix default
    ap.add_argument("--rho", type=float, default=0.2)          # SCL
    ap.add_argument("--no_normal", action="store_true")
    ap.add_argument("--gram_warmup", type=int, default=2000)   # Difix default
    ap.add_argument("--lam_l2", type=float, default=1.0)
    ap.add_argument("--lam_lpips", type=float, default=1.0)
    ap.add_argument("--lam_ssim", type=float, default=1.0)
    ap.add_argument("--lam_gram", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=92)          # 4 views per test scene, fixed
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optim", default="adamw", choices=["adamw8bit", "adamw"])
    ap.add_argument("--overfit", type=int, default=0)       # debug: train on the first N pairs only
    ap.add_argument("--skip", default="train", choices=["train", "freeze", "off"])  # Difix skip-conv base weights
    ap.add_argument("--freeze_unet", action="store_true")  # train decoder LoRA + skip convs + PoseNet only
    ap.add_argument("--early_val", type=int, default=0)      # extra val every N steps while step <= early_until
    ap.add_argument("--early_until", type=int, default=1000)
    ap.add_argument("--stop_below", type=float, default=None)  # stop if val PSNR < this while step <= early_until
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    import lpips, torchvision, bitsandbytes as bnb
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    model = CrowdRefiner(use_normal=not args.no_normal, freeze_unet=args.freeze_unet)
    if args.skip != "train":
        for i in range(1, 5):
            getattr(model.net.vae.decoder, f"skip_conv_{i}").weight.requires_grad_(False)
    if args.skip == "off":
        model.net.vae.decoder.ignore_skip = True
    lp = lpips.LPIPS(net="vgg").cuda().requires_grad_(False)

    if args.eval_only:
        model.load(torch.load(args.ckpt, map_location="cuda"))
        items = [(s, v) for s in TEST_SCENES for v in range(N_VIEWS)]
        r = evaluate(model, lp, items)
        r.update(ckpt=args.ckpt, n=len(items))
        print(json.dumps(r))
        with open(os.path.join(args.out, "test_full.json"), "w") as f:
            json.dump(r, f, indent=1)
        return

    vgg = torchvision.models.vgg16(pretrained=True).features.cuda().requires_grad_(False)
    rng_val = random.Random(123)
    val_items = [(s, v) for s in TEST_SCENES for v in rng_val.sample(range(N_VIEWS), args.n_val // len(TEST_SCENES))]
    params = model.trainable()
    if args.optim == "adamw":
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2, foreach=False)  # foreach temporaries OOM
    else:
        opt = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))

    step = 0
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cuda")
        model.load(sd); opt.load_state_dict(sd["opt"]); sched.load_state_dict(sd["sched"]); step = sd["step"]
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    print("trainable M", sum(p.numel() for p in params) / 1e6, flush=True)

    ds_tr = Pairs(TRAIN_SCENES)
    if args.overfit:
        ds_tr.items = ds_tr.items[:args.overfit]
    dl = torch.utils.data.DataLoader(ds_tr, batch_size=1, shuffle=True, num_workers=4,
                                     drop_last=True, persistent_workers=True)
    it = iter(dl)
    logf = open(os.path.join(args.out, "log.jsonl"), "a")
    mean, std = IMNET_MEAN.cuda(), IMNET_STD.cuda()
    acc, t0 = {}, time.time()
    if step == 0:
        r = evaluate(model, lp, val_items); r["step"] = 0
        logf.write(json.dumps({"val": r}) + "\n"); logf.flush(); print("val", r, flush=True)
    while step < args.steps:
        for _ in range(args.accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(dl); b = next(it)
            x, y, n = b["coarse"].cuda(), b["gt"].cuda(), b["normal"].cuda()
            scl = random.random() < args.rho
            if scl:                                           # SCL identity sample (R_gt, R_gt)
                x = y
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x, n).float()
            with torch.autocast("cuda", enabled=False):      # losses in fp32: SSIM's E[x^2]-E[x]^2 breaks in bf16
                l_l2 = F.mse_loss(p, y)
                l_lp = lp(p, y).mean()
                l_ss = 1 - ssim(p * 0.5 + 0.5, y * 0.5 + 0.5)
                loss = args.lam_l2 * l_l2 + args.lam_lpips * l_lp + args.lam_ssim * l_ss
                l_gr = torch.zeros((), device="cuda")
                if args.lam_gram > 0 and step > args.gram_warmup:   # Difix: random 400x400 crop
                    H, W = p.shape[-2:]
                    t, l = random.randint(0, H - 400), random.randint(0, W - 400)
                    pc = ((p * 0.5 + 0.5 - mean) / std)[..., t:t + 400, l:l + 400]
                    yc = ((y * 0.5 + 0.5 - mean) / std)[..., t:t + 400, l:l + 400]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        l_gr = gram_loss(pc.to(torch.bfloat16), yc.to(torch.bfloat16), vgg).float()
                    loss = loss + args.lam_gram * l_gr
            (loss / args.accum).backward()
            for k, v in dict(loss=loss, l2=l_l2, lpips=l_lp, ssim=l_ss, gram=l_gr).items():
                acc.setdefault(k, []).append(v.item())
            acc.setdefault("scl", []).append(float(scl))
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        acc.setdefault("gnorm", []).append(gn.item())

        if step % args.log_every == 0:
            r = {k: float(np.mean(v)) for k, v in acc.items()}
            r.update(step=step, lr=sched.get_last_lr()[0], s_per_step=(time.time() - t0) / args.log_every,
                     mem_gb=torch.cuda.max_memory_allocated() / 2**30)
            logf.write(json.dumps(r) + "\n"); logf.flush()
            print(json.dumps(r), flush=True)
            acc, t0 = {}, time.time()
        early = args.early_val > 0 and step <= args.early_until and step % args.early_val == 0
        if step % args.val_every == 0 or step == args.steps or early:
            r = evaluate(model, lp, val_items); r["step"] = step
            logf.write(json.dumps({"val": r}) + "\n"); logf.flush(); print("val", r, flush=True)
            t0 = time.time()
            if args.stop_below is not None and step <= args.early_until and r["psnr"] < args.stop_below:
                print(f"STOP: val psnr {r['psnr']:.2f} < {args.stop_below} at step {step}", flush=True)
                logf.write(json.dumps({"stopped": step, "psnr": r["psnr"]}) + "\n"); logf.flush()
                sd = model.state(); sd.update(step=step, args=vars(args))
                torch.save(sd, os.path.join(args.out, f"ckpt_{step:05d}_stopped.pt"))
                break
        if step % args.save_every == 0 or step == args.steps:
            sd = model.state(); sd.update(opt=opt.state_dict(), sched=sched.state_dict(), step=step, args=vars(args))
            torch.save(sd, os.path.join(args.out, f"ckpt_{step:05d}.pt"))
            t0 = time.time()


if __name__ == "__main__":
    main()
