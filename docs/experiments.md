# Experiment log

Every training and evaluation run, with the details needed for reporting.
Choices and their reasons are in `docs/decisions.md`. Paper = CrowdGaussian (arXiv 2603.17779).

Hardware: lab server, 2× NVIDIA GeForce RTX 4090 (24 GB, 450 W). Shared with other users, so
the free memory changes from run to run (noted per run).

---

## LORM (Stage 1): shared setup

| Item | Value | Source |
|---|---|---|
| Base model | LHM-500M-HF (commit 4f88aae of the LHM repo) | paper §4.1 |
| Trainable | LoRA in the MBHT transformer only; Sapiens, DINOv2, Gaussian decoder frozen | paper §3.2, Fig 3 |
| LoRA | rank 32, alpha 32, dropout 0 | rank: paper Supp F; alpha: ours |
| Optimizer | AdamW, lr 1e-4, no schedule, batch 1 image | AdamW + lr: paper Supp F; batch: ours (paper does not say) |
| Loss | Eq 4: λ_rgb·MSE + λ_ssim·(1 − SSIM), λ = 1 / 1, SSIM window 11 (kornia) | form: paper; weights: ours |
| Views | 24 horizontal 360° orbit views per step, dist 3.0, focal 700, 512² | 24 views: paper Supp A/F; camera: ours |
| Data | 1,000 DeepFashion-MultiModal full-body images (1,002 selected, 2 dropped by LHM's pose estimator) | paper uses 1,002 HuGe100K frontal images; HuGe100K not available |
| Teacher targets | frozen LHM renders of the clean crop, precomputed (`scripts/lorm_prep.py`) | paper Eq 2 |
| Student input | same crop with a Supp-A mask (Bézier + keypoint ellipses), white fill | paper §3.2 / Supp A |
| Crop (P1) | crop box from the full (unoccluded) person mask; head bbox from the clean crop | ours |
| Shape / pose | multiHMR betas on the full image, shared by teacher and student; canonical zero pose | ours |
| Precision | bf16 autocast; frozen encoders in bf16 | ours (memory) |
| Memory tricks | transformer gradient checkpointing, chunked feed-forward, views rendered/backpropagated in chunks | ours; same math |
| Seed | 0 (same image / mask / view order in every run) | ours |
| Code | `scripts/train_lorm.py` | |

## LORM training runs

| Run | LoRA scope | Linear layers | LoRA params | Iters | Views / chunk | FF chunk | Encoders on | Peak mem | Time | s / it | Date (CST) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_P1_V24 | A: every Linear in the transformer | 135 | 15.42 M | 2000 | 24 / 8 | 2048 | GPU 1 | 9.87 GB | 2 h 49 min | 5.08 | 2026-12-10 15:16–18:06 |
| B_P1_V24 | B: attention projections only | 78 | 5.11 M | 500 | 24 / 4 | 2048 | GPU 0 (same GPU) | 10.87 GB | 1 h 12 min | 8.58 | 2026-12-12 15:59–17:11 |
| C_P1_V24 | C: attention + feed-forward | 114 | 11.01 M | 500 | 24 / 4 → 2 → 1 | 2048 → 1024 → 512 | GPU 0 (same GPU) | OOM | — | — | 2026-12-12, 3 attempts, all OOM at step 1 |

Loss (mean of logged steps):

| Run | it 1–100 | it 401–500 | last 100 |
|---|---|---|---|
| A_P1_V24 | 0.061 | 0.045 | 0.035 (it 1901–2000) |
| B_P1_V24 | 0.064 | 0.045 | 0.045 |

Notes:
- Chunk sizes change memory and speed only; the gradient is the same (each chunk's loss is
  weighted by its share of views).
- B and C ran slower because GPU 1 was held by another user, so the encoders shared GPU 0.
- C first failed with OOM at step 1 (view chunk 4, FF chunk 2048; GPU 0 had ~12.4 GB free).
  Retried with view chunk 2 / FF chunk 1024 and 1 / 512: still OOM at step 1, so activations are
  not the limit. Inference: weights + frozen encoders on one GPU exceed ~12.4 GB once the FF
  layers carry LoRA (A has FF LoRA too and fit only with encoders on GPU 1). C needs GPU 1 free.
- Outputs: `/var/tmp/thomas/lorm_runs/<run>/` (args.json, log.jsonl, lora_XXXXX.pt, previews).

---

## Evaluation: THuman2.1 (Table 1 / Table 2)

Protocol (`scripts/eval_thuman.py`, details in `docs/decisions.md` "Step 1 — Eval program"):
- 500 eval subjects (seed 0, `data/thuman_split.json`), GT = unlit scan renders from 24 orbit views.
- Input = view 0 at 1024², occluded by a white rect / Bézier mask.
  t1: ratio ~ U(0.2, 0.6); r20 / r40 / r60: fixed ratio (± 0.02); clean: no mask.
- Reconstruction posed with the GT SMPL-X fit and rendered with the GT cameras.
- Metrics: PSNR, SSIM (skimage), LPIPS-VGG (inputs mapped to [−1, 1]), silhouette IoU; mean over
  24 views, then over subjects. Our LPIPS scale is ~0.08; the paper reports ~1.0, cause unknown.

### Bug found and fixed (2026-12-12)
- THuman2.1 scans 0000–0525 are y-up, scans ≥ 0526 are z-up (verified on all fits). The first
  eval version orbited around y for every subject, so 396 / 500 subjects were seen lying down.
- Fix: orbit around each scan's up axis. For y-up subjects the cameras are identical (diff 0.0),
  so their old scores were kept; the other 396 were re-rendered and re-scored.
- All results before the fix are invalid (backup: `/var/tmp/thomas/eval/bad_scores/`).

### Results (after the fix, 500 subjects)

Table 1 style (LHM → LORM-A 2000 it; % = share of subjects where LORM is better):

| Input | PSNR ↑ | SSIM ↑ | LPIPS ↓ | IoU ↑ |
|---|---|---|---|---|
| clean | 22.34 → 22.53 (86%) | 0.926 → 0.927 (94%) | 0.078 → 0.081 (0%) | 0.878 → 0.879 (58%) |
| t1 | 21.27 → 22.09 (94%) | 0.920 → 0.925 (98%) | 0.085 → 0.088 (15%) | 0.850 → 0.875 (91%) |

Paper Table 1: LHM 18.171 / 0.918 / 1.012 → LORM 18.566 / 0.923 / 0.956.

Table 2 style (fixed occlusion ratio, 500 subjects):

| Ratio | LHM PSNR / SSIM / LPIPS / IoU | LORM-A 2000 PSNR / SSIM / LPIPS / IoU | ΔPSNR |
|---|---|---|---|
| 20% | 21.78 / 0.923 / 0.081 / 0.856 | 22.40 / 0.927 / 0.084 / 0.877 | +0.62 |
| 40% | 21.28 / 0.920 / 0.084 / 0.846 | 22.13 / 0.925 / 0.087 / 0.874 | +0.85 |
| 60% | 20.61 / 0.917 / 0.088 / 0.849 | 21.52 / 0.923 / 0.092 / 0.871 | +0.91 |

Paper Table 2 (LHM → LORM PSNR): 17.945 → 18.428, 17.709 → 18.199, 17.551 → 18.116 (+0.48 / +0.49 / +0.57).

Iterations and LoRA scope (500 subjects):

| Model | t1 PSNR / SSIM / LPIPS / IoU | clean PSNR / SSIM / LPIPS / IoU |
|---|---|---|
| LHM | 21.27 / 0.920 / 0.085 / 0.850 | 22.34 / 0.926 / 0.078 / 0.878 |
| A 500 it | 22.05 / 0.925 / 0.087 / 0.874 | 22.60 / 0.928 / 0.081 / 0.880 |
| A 1000 it | 22.15 / 0.926 / 0.087 / 0.876 | — |
| A 1500 it | 22.15 / 0.926 / 0.088 / 0.875 | — |
| A 2000 it | 22.09 / 0.925 / 0.088 / 0.875 | 22.53 / 0.927 / 0.081 / 0.879 |
| B 500 it | 21.91 / 0.925 / 0.086 / 0.873 | 22.50 / 0.927 / 0.080 / 0.879 |
| C 500 it | not trained (OOM) | |

Outputs: `/var/tmp/thomas/eval/<name>/` (scores.jsonl, summary.json, vis/).

### Observations so far
- Most of the PSNR gain comes from occlusion handling: +0.82 dB with t1 masks vs +0.19 dB clean.
- LORM is blurrier than LHM: LPIPS is worse for every subject on clean inputs (visual check:
  knit texture and face edges smoothed; `/var/tmp/thomas/eval/figs/cmp_0005.png`).
- Gain grows with occlusion (+0.62 / +0.85 / +0.91 dB at 20 / 40 / 60%), as in the paper's Table 2.
- A saturates by 500–1000 it. B (attention only, 1/3 of A's LoRA params) is 0.14 dB behind A at
  500 it on t1 and slightly less blurry (LPIPS 0.086 vs 0.087).

---

## CrowdRefiner data (Step 3), built 2026-12-13

Code: `scripts/refiner_data.py` (layout → gt → coarse), `crowdgs/scenes.py`; choices in `docs/decisions.md` "Step 3".
Output: `/var/tmp/thomas/refiner_data/scene_XXX/` (3.7 GB): scene.json, cams.npz, input.png, ids.png,
person_k.png, crop_k.png, gt/000–125.png (RGBA), coarse/000–125.png (RGBA), normal/000–125.png,
coarse_input.png, normal_input.png, coarse_meta.json.

| Item | Value |
|---|---|
| Scenes | 114 (train 0–90, test 91–113) |
| People | 462 (each refiner-split id once); per scene: 2 → 25 scenes, 3 → 13, 4 → 31, 5 → 21, 6 → 24 |
| Views | 126 per scene, all scenes complete (GT, coarse, normal) |
| LORM | A_P1_V24 lora_02000.pt; 0 face-detection failures |
| Visible fraction in the input photo | mean 0.84; occluded (< 0.99) 38% of people; < 0.8: 26%; < 0.6: 20%; < 0.4: 11% |
| Time (GPU 0, shared) | layout 38 min (CPU); GT ≈ 70–100 s / scene; coarse ≈ 27 s / scene |

Incidents:
- First GT renderer (pytorch3d naive raster + Phong shader) took 4.6 s / view; switched to binned raster +
  direct texture sampling: 0.44 s / view for 4 people, max pixel diff 0.002 vs the old output.
- Hemisphere radius changed 5.0 → 4.0 m after the first scene (people were ~150 px tall); cameras recomputed
  for all scenes before rendering.
- Two GT processes in parallel ran out of GPU memory (textures ≈ 768 MB per scan, 6-person scenes);
  scenes 57–113 re-rendered with one process.

## CrowdRefiner — prep (2026-12-13)

- Code base: nv-tlabs/Difix3D @ c76edc5 (third_party/Difix3D, not committed).
- Env: /var/tmp/thomas/envs/difix — py3.10, torch 2.3.0+cu121, xformers 0.0.26.post1, diffusers 0.25.1, peft 0.9.0, transformers 4.38.0, bitsandbytes 0.43.1.
- Weights: stabilityai/sd-turbo in HF_HOME=/var/tmp/thomas/hf (4.9 GB on disk).
- Param count (measured): UNet 865.9 M, VAE 83.7 M.
- Memory estimate (arithmetic, not measured): full-UNet AdamW fp32 = weights 3.5 + grads 3.5 + Adam states 6.9 ≈ 13.9 GB before activations. 8-bit Adam states ≈ 1.7 GB → ≈ 8.7 GB before activations.
- Memory test: blocked. On 2026-12-13, GPU0 held rayray9 app.py 11.8 GB + vicson judge_vlm.py 9.8 GB; GPU1 held shangjung gpu_hold.py 20.9 GB. A watcher (/var/tmp/thomas/refiner_mem/wait_and_test.sh) runs the tests (8bit_ckpt, full_ckpt, 8bit, full; batch 2, 512², bf16 autocast) when a GPU has ≥13 GB free. Log: /var/tmp/thomas/refiner_mem/log.txt.

### Memory tests (2026-12-14)

All at 512², bf16 autocast, xformers, loss = L2 + LPIPS(vgg) + Gram, random inputs, 3 steps.

| Test | GPU (free) | Batch | Result |
|---|---|---|---|
| 8bit + UNet ckpt | GPU1 (24 GB) | 2 | step 0 peak 21.50 GB, OOM at step 1 |
| AdamW + UNet ckpt | GPU1 (24 GB) | 2 | step 0 peak 21.50 GB, OOM at step 1 |
| 8bit, no ckpt | GPU1 (24 GB) | 2 | OOM at step 0 |
| AdamW, no ckpt | GPU1 (24 GB) | 2 | OOM at step 0 |
| 8bit + UNet ckpt | GPU0 (12 GB) | 1 | OOM in forward (model load 4.94 GB) |
| 8bit + UNet ckpt + VAE-decoder up_block ckpt + text encoder & VAE encoder in bf16 | GPU0 (12 GB) | 1 | **works: peak 10.13 GB, 0.80–0.86 s/it** (some cuDNN "plan failed" fallbacks, i.e. near the limit) |

- Finding: Difix's custom VAE decoder (with skip convs) has no gradient checkpointing; at 512² it holds most of the activation memory. Wrapping each decoder up_block in torch.utils.checkpoint fixes this.
- Plan: batch 1 × grad-accum 2 = effective batch 2 (paper: batch 2). AdamW8bit replaces AdamW (deviation from paper, forced by memory). **Corrected 2026-12-14:** the limit was the shared GPU (only ~12 GB free), not the model; see "Optimizer re-check" below. Standard AdamW is now the default.

### Trainer (scripts/train_refiner.py, md5 8898812d…)

Paper facts used (arXiv 2603.17779 §3.3, Supp F): SD-Turbo single step τ=200 (Difix timestep 199); VAE decoder LoRA r4; VAE encoder frozen; SMPL normal map through a "lightweight pose encoder" injected into the UNet; loss L2+LPIPS+SSIM+Gram; ~10k steps, batch 2, AdamW lr 2e-5; SCL = replace the input with R_gt at p=0.2.

| Setting | Value | Source |
|---|---|---|
| Base | Difix(lora_rank_vae=4, timestep=199), full UNet trained | Difix3D code; paper |
| PoseNet | conv 3→16→32→64→128 (3 stride-2) → zero-init conv 320, 64×64; added to `unet.conv_in` output via forward hook | **our choice** (paper gives no architecture) |
| Prompt | "remove degradation", embedding cached, CLIP freed | Difix default |
| Loss | L2 + LPIPS(vgg) + (1−SSIM, kornia 11×11) + Gram (VGG16, random 400² crop, after 2000 steps), all λ=1 | weights: Difix defaults; paper gives none |
| Optimizer | PagedAdamW8bit, lr 2e-5, wd 1e-2, linear warmup 500 then constant, grad clip 1.0 | lr paper; rest Difix; 8-bit = memory |
| Batch | 1 × grad-accum 2 (= paper batch 2) | paper |
| Steps | 10,000 optimizer steps | paper |
| SCL | ρ=0.2 | paper |
| Data | train scenes 0–90 (91) × 126 views = 11,466 pairs; white bg | paper split sizes |
| Val (during training) | fixed 92 pairs = 4 random views × 23 test scenes (91–113), seed 123; PSNR/SSIM/LPIPS; `_in` = coarse vs GT (no refiner) | ours |
| Precision / memory | bf16 autocast; UNet grad ckpt; VAE decoder up_block ckpt; VAE encoder bf16; `expandable_segments` | ours |

Memory notes: with grad-accum 2 the 3.3 GB of fp32 grads stay alive during the second forward → peak 11.1 GB (does not fit GPU0's 12 GB with rayray9 present). batch 1 without accum: peak 7.9 GB, 0.45 s/step (smoke test on GPU0).

Gram-loss scale: Difix's gram_loss is not normalised by h·w inside the Gram matrix; in the smoke test it was ≈108 vs L2 0.03 / LPIPS 0.16, gnorm ≈3000 (clipped to 1). This is the Difix default (README uses λ_gram 1.0) — watch val after step 2000.

### Run R1 `full` (started 2026-12-14 01:24 CST)

- Command: `CUDA_VISIBLE_DEVICES=1 python -I scripts/train_refiner.py --out /var/tmp/thomas/refiner_runs/full --accum 2 --steps 10000` (env: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True).
- GPU1 (shangjung's gpu_hold.py was gone at launch; cookies evals using ~9 GB alongside).
- Peak 11.14 GB allocated (12.9 GB process), 1.34 s/step → ≈3.7 h expected.
- Step-0 val (= SD-Turbo+Difix init, no training): PSNR 20.94 / SSIM 0.882 / LPIPS 0.148; coarse input itself: 20.75 / 0.885 / 0.111.
- Checkpoints every 2000 steps (5.2 GB each incl. optimizer state), val every 1000.

**R1 `full` aborted.** (a) Run on GPU1 crashed at ~step 150–200: `CUDA error: illegal memory access` inside bitsandbytes PagedAdamW8bit.step (log kept at refiner_runs/full_crash_paged). Switched to non-paged AdamW8bit. (b) Relaunch on GPU1 OOM: yi-ray's process took 10.7 GB of GPU1 (refiner_runs/full_oom_gpu1).

### Run R1b `r1_b1` (started 2026-12-14 ~11:10 CST, GPU0) — main run

- `CUDA_VISIBLE_DEVICES=0 python -I scripts/train_refiner.py --out /var/tmp/thomas/refiner_runs/r1_b1 --accum 1 --steps 20000 --warmup 1000 --gram_warmup 4000 --val_every 2000 --save_every 4000` (script md5 5a3ff131…, AdamW8bit non-paged).
- Deviation: batch 1 × 20k steps instead of batch 2 × 10k steps (same 20k samples seen; step-based warmups ×2). Forced by memory (accum-2 needs ~12.9 GB; GPU0 has 12 GB, GPU1 shared).
- Peak 9.52 GB allocated, 0.43 s/step → ≈2.4 h + val.

**R1b stopped at ~step 8,600 / 20,000 (2026-12-14) — training diverged.**

| Step | val PSNR | SSIM | LPIPS |
|---|---|---|---|
| 0 | 20.94 | 0.882 | 0.148 |
| 2000 | 13.16 | 0.825 | 0.160 |
| 4000 | 13.58 | 0.831 | 0.150 |
| 6000 | 15.94 | 0.844 | 0.111 |
| 8000 | 15.86 | 0.838 | 0.116 |

Train L2 (50-step mean): 0.028 at step 50 → 0.135 at 550 → 0.18 at 1550 (rises before the Gram loss starts at 4000), so the divergence is not caused by Gram. Coarse input itself scores 20.75 / 0.885 / 0.111. Suspects (not yet tested): lr 2e-5 on the full UNet (Difix default 5e-6), 8-bit AdamW, PoseNet hook. Stopped to free GPU0 for the HMR-pose eval. Checkpoints 4000, 8000 kept.

### Per-subject t1 gain, LHM → LORM-A 2000 it (computed 2026-12-14)
- Mean +0.82 dB, median +0.63 dB, LORM better on 93.8% of 500 subjects.
- Largest gains are heavy occlusions: 1230 +5.86 (56%), 1469 +5.74, 2439 +5.36.
- Visual check 0018 (+2.53 dB, 56% occluded, whole torso hidden): LHM hallucinates a sharp black top and male head;
  LORM outputs a blurry skin/brown torso. Both wrong; LORM's average-colored guess scores higher in PSNR.
  Inference (not tested): part of LORM's PSNR gain is MSE-favored blur, consistent with LPIPS 0.085 → 0.088.
- Figure: `scratchpad/deckimg/occ_cmp.png` (0010 + 0018, input / GT / LHM / LORM, front + back); deck slide res-qual-occ.
- Queued after HMR chain: clean eval of A 1000 it and A 1500 it (`/var/tmp/thomas/eval/chain_clean_mid.sh`).

### Qualitative pick: 18 candidate subjects re-rendered (2026-12-14, GPU1)
- Picked from lhm_t1 vs A 2000 it t1 scores: top-6 PSNR gain, top-6 IoU gain, 6 near-median gain with ratio > 0.35.
- Outputs `/var/tmp/thomas/eval/{lhm_pick,A2000_pick}/` (same masks as the full run: seed (0, sid); scores match).
- Finding: subjects with large IoU gain show the paper's LHM failure mode. LHM leaves see-through (white,
  streaky) regions where the input was masked, and LORM fills them. Examples: 1604 (IoU 0.645 → 0.892),
  1983 (0.658 → 0.868), 1657 (0.567 → 0.865). On 1230, LHM invents a dark top and LORM keeps the visible pink.
- Deck slide res-qual-occ now uses 1604 / 1983 / 1230 (`scratchpad/deckimg/occ_cmp2.png`). These are best
  cases, not typical (mean +0.82 dB, median +0.63 dB).

### Optimizer re-check: standard AdamW vs 8-bit (2026-12-14, GPU1 with ~15 GB free)

Question: was 8-bit AdamW forced by the model, or only by the shared GPU at the time (GPU0 had ~12 GB free)?
Setup: final trainer config (UNet + decoder up_block ckpt, bf16 frozen parts), batch 1, 40 steps, Gram on from step 0, real data.
Trainable 867.44 M. `mem_gb` = torch.cuda.max_memory_allocated.

| Optimizer | Result | Peak alloc | s / step (steps 21–40) |
|---|---|---|---|
| AdamW8bit (bitsandbytes) | runs | 9.53 GB | 0.74 |
| torch AdamW, default (foreach) | OOM at first optimizer step | — | — |
| torch AdamW, foreach=False | runs | 14.37 GB | 0.48 |

- Conclusion: 8-bit was only needed because of the shared GPU. Standard AdamW (fp32 states, as in the paper) fits with ≥ ~16 GB free.
- Change: `scripts/train_refiner.py` gets `--optim {adamw, adamw8bit}`, default `adamw` with foreach=False (foreach's temporary copies caused the OOM).
- R1b (diverged) was run with AdamW8bit; that record stays as is. The next run uses standard AdamW, which also removes 8-bit as a divergence suspect.
- Side note: first attempt failed with "No space left on device" because HF_HOME was unset and `/home` (shared 7 TB) is 100% full; rerun with HF_HOME=/var/tmp/thomas/hf, TORCH_HOME=/var/tmp/thomas/torchhub.

### Eval with HMR-estimated SMPL-X instead of GT pose (finished 2026-12-14)

Why: the paper's pipeline gets SMPL-X from an HMR model (§3.1; Supp E: PromptHMR); Supp F does not say which pose
its THuman eval uses. Our earlier numbers used the GT THuman SMPL-X fit.
Estimator: multiHMR (`multiHMR_896_L.pt`, LHM's PoseEstimator), not PromptHMR (its setup needs an SMPL-X login
and Google Drive downloads). Run on the occluded 1024² input with the true intrinsics; largest detection; det_thresh 0.3.
Modes: `hmr_pose` = estimated pose/shape/orientation, pelvis moved onto GT pelvis; `hmr_full` = everything estimated.
Code: `scripts/eval_thuman.py --pose`. Chain: `/var/tmp/thomas/eval/chain_hmr.sh` on GPU0, LORM = A 2000 it, setting t1.

Skips: 80 / 500 subjects "hmr: no human" (multiHMR found nobody in the occluded input). Same 80 in all 4 runs.
These are harder subjects: under GT pose, LHM 19.77 / LORM 21.07 dB on them (gain +1.30).
All rows below use the same 420 subjects (PSNR / SSIM / LPIPS / IoU):

| Pose | LHM | LORM | PSNR gain |
|---|---|---|---|
| GT fit | 21.56 / 0.922 / 0.083 / 0.850 | 22.29 / 0.926 / 0.086 / 0.876 | +0.73 |
| hmr_pose | 17.41 / 0.894 / 0.115 / 0.650 | 17.60 / 0.897 / 0.117 / 0.665 | +0.20 |
| hmr_full | 15.69 / 0.879 / 0.136 / 0.497 | 15.82 / 0.882 / 0.139 / 0.508 | +0.13 |
| paper Table 1 (500, pose source not stated) | 18.171 / 0.918 / 1.012 | 18.566 / 0.923 / 0.956 | +0.40 |

- With estimated pose, our LHM PSNR (17.4) falls to near the paper's (18.17). So most of the gap between our
  GT-pose numbers and the paper is pose misalignment, not model quality (inference; protocol still differs).
- LORM gain shrinks from +0.73 to +0.20 / +0.13: misalignment error dominates the MSE, so fixing occlusion moves PSNR less.
- LPIPS scale still differs ~10x from the paper (0.11 vs 1.0); cause unknown.
- Outputs: `/var/tmp/thomas/eval/{lhm,A2000}_t1_hmr_{pose,full}/`.

### Run R2 `r2_frozen` (started 2026-12-27, GPU1) — restart after R1b divergence
- Change vs R1b: UNet frozen (`--freeze_unet`, new flag). Trained: VAE decoder LoRA r4 + Difix skip convs + PoseNet (paper §3.3 names decoder LoRA + pose encoder; skip convs are Difix's decoder part, kept trainable). Standard AdamW (foreach=False). Batch 1 × accum 2 = paper batch 2. 10k steps, lr 2e-5, warmup 500, Gram after 2000.
- Early-stop rule: val every 250 steps up to 1000; stop if val PSNR < 20.75 (= coarse input score).
- Command: `CUDA_VISIBLE_DEVICES=1 python -I scripts/train_refiner.py --out /var/tmp/thomas/refiner_runs/r2_frozen --freeze_unet --optim adamw --lr 2e-5 --accum 2 --steps 10000 --val_every 1000 --save_every 2000 --early_val 250 --early_until 1000 --stop_below 20.75` (script md5 f9739bdb…; env HF_HOME=/var/tmp/thomas/hf, expandable_segments).
- Checkpoints no longer contain the UNet when frozen (only VAE LoRA/skip + PoseNet + optimizer).
- Step 0 val: 20.94 / 0.882 / 0.148 (same as R1b). Step 50: peak 7.87 GB, 0.96 s/step (≈2.7 h for 10k), gnorm ≈45.
- **R2 stopped at step 250 by the rule: val PSNR 19.20** (SSIM 0.852, LPIPS 0.142). Train L2 0.027 (step 50) → 0.044 (step 250), gnorm 45–300. So freezing the UNet did not fix it.

### Refiner debug runs (2026-12-27, GPU1, all `--freeze_unet`)
| Run | Change | Result |
|---|---|---|
| d1_nonormal | no PoseNet, 250 steps | val PSNR 20.94 → 20.14 (125) → 19.35 (250): PoseNet is not the cause |
| d2_lr2e6 | lr 2e-6, 250 steps | 20.94 → 20.94 → 20.84, LPIPS 0.148 → 0.140: slower, same direction |
| d3_overfit1 | 1 training pair, rho 0, lr 1e-5, 200 steps | loss 0.40 → 0.35 only; L2 0.049 → 0.080 (step 50) → 0.054 |
| d4_skipfreeze | d3 + skip-conv base weights frozen | still noisy, L2 0.049 → 0.065 |
| d5_skipoff | d3 + skips off (`ignore_skip`) | still noisy; 1−SSIM jumps 0.18 ↔ 0.73 while L2 stays ≈0.05 |
| d6_fp32loss | d3 + losses computed in fp32 (outside autocast) | **loss 0.36 → 0.19 smoothly, L2 0.049 → 0.033, LPIPS 0.157 → 0.056, gnorm 1.3–10** |

- **Bug found:** L2 / LPIPS / SSIM were computed inside `torch.autocast(bf16)`. SSIM (kornia, E[x²]−E[x]²) is wrong in bf16 → large, noisy gradients. R1b had the same bug; it is the likely cause of its divergence (not re-run).
- Fix: losses in fp32 (`autocast(enabled=False)`); Gram keeps bf16 VGG features, cast to fp32. New debug flags: `--overfit N`, `--skip {train,freeze,off}`.

### Run R2b `r2b_frozen` (started 2026-12-27, GPU1) — R2 settings + fp32-loss fix
- Same command as R2 with `--out /var/tmp/thomas/refiner_runs/r2b_frozen` (script with fp32 losses).

| Step | val PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| coarse input (no refiner) | 20.75 | 0.885 | 0.111 |
| 0 | 20.94 | 0.882 | 0.148 |
| 250 | 20.80 | 0.885 | 0.095 |
| 500 | 20.92 | 0.887 | 0.087 |
| 750 | 20.99 | 0.887 | 0.085 |
| 1000 | 21.00 | 0.887 | 0.085 |

- Passed the early-stop rule (all ≥ 20.75). Gram loss starts after step 2000; val every 1000 from here.
- Gram loss on (after step 2000): gram ≈ 14.6 (step 2050) → 3.7 (3000), gnorm 1,200–3,800 (clipped to 1), vs L2+LPIPS+SSIM ≈ 0.2. **val at 2000: 21.11 / 0.888 / 0.083; at 3000: 20.10 / 0.871 / 0.086** → Gram at λ=1 (Difix default; paper gives no weights) costs 1 dB PSNR.
- GPU1 shared with another user from ~step 2400 → 1.30 s/step.

### Run R2c `r2c_gram001` (started 2026-12-27 ~15:15, GPU1) — branch of R2b
- Resume from r2b_frozen/ckpt_02000.pt (model + optimizer + scheduler), same args except `--lam_gram 0.01` (no early-stop rule). R2b keeps running with λ_gram = 1 for comparison.
- R2b stopped by hand at ~step 4050 (2026-12-27): val 3000 20.10, 4000 20.01 (no recovery with λ_gram 1); freed GPU1 for R2c (GPU1 shared, R2c was 2.2 s/step). ckpt_02000 and ckpt_04000 kept.
- R2c val at 3000: **20.35 / 0.879 / 0.082** (vs 2000: 21.11 / 0.888 / 0.083). λ_gram 0.01 still costs 0.76 dB PSNR, LPIPS about the same.

### Run R2d `r2d_nogram` (started 2026-12-27, GPU1) — branch of R2b
- Resume from r2b_frozen/ckpt_02000.pt, `--lam_gram 0` (L2 + LPIPS + SSIM only). Runs alongside R2c.
- R2d first launch OOM (GPU1 had ~5.7 GB free; log in r2d_nogram_oom). Watcher /var/tmp/thomas/refiner_runs/launch_r2d.sh starts it when any GPU has ≥ 10 GB free.

| From ckpt 2000 | λ_gram | val 3000 (PSNR / SSIM / LPIPS) | val 4000 |
|---|---|---|---|
| R2b | 1 | 20.10 / 0.871 / 0.086 | 20.01 / 0.870 / 0.086 |
| R2c | 0.01 | 20.35 / 0.879 / 0.082 | 20.29 / 0.879 / 0.082 |
| R2d | 0 | **21.16 / 0.889 / 0.083** | — |

- Conclusion: the PSNR drop after step 2000 is caused by the Gram loss (even at λ 0.01); without Gram, PSNR keeps rising and LPIPS is the same. R2c stopped by hand at ~step 4000 (ckpt_04000 kept) so R2d runs alone on GPU1.

R2d val (92 pairs; coarse input 20.75 / 0.885 / 0.111):

| Step | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| 2000 (from R2b) | 21.11 | 0.888 | 0.083 |
| 3000 | 21.16 | 0.889 | 0.083 |
| 4000 | 21.25 | 0.889 | 0.082 |
| 5000 | 21.32 | 0.890 | 0.082 |
| 6000 | 21.45 | 0.891 | 0.081 |
| 7000 | 21.36 | 0.892 | 0.080 |
| 8000 | 21.53 | 0.892 | 0.080 |
| 9000 | 21.52 | 0.893 | 0.080 |
| 10000 | **21.58** | **0.893** | **0.079** |

- Finished 2026-12-27 evening; GPU1 shared, 1.3–2.3 s/step. Checkpoints 4000–10000 kept (18 MB each). Full test-set eval of ckpt_10000 started automatically (r2d_after.sh → r2d_nogram/test_full.json).

**R2d full test set (ckpt_10000; 23 test scenes 91–113 × 126 views = 2,898 pairs; image-level, refiner output vs GT render):**

| | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Coarse (LORM render, no refiner) | 20.90 | 0.886 | 0.111 |
| R2d refiner | **21.69** | **0.894** | **0.079** |
| Paper Table 3 full (SCL + normal) | 20.79 | — | — |

- Paper's 2,622 test pairs = 23 × 114 views; ours 23 × 126. Different coarse (our LORM), different scenes (our layout) → not directly comparable. Our R2d has no Gram loss (deviation).
