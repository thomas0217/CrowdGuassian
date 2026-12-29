# Reproduction decisions

Status legend: **paper** = stated in the paper; **ours** = our choice (not in paper).

## Step 1 — Single-person eval protocol (Table 1)

| # | Item | Source | Decision |
|---|------|--------|----------|
| 1 | Test set | paper (Supp F): 500 THuman2.1 samples | ours: random 500, fixed seed |
| 2 | Views | paper (Supp F): 24 views, horizontal 360° orbit | ours: distance/FOV tuned so LHM ≈ 18.171 / 0.918 / 1.012 |
| 3 | Background / region | not in paper | ours: white bg, full-image metrics; person-only PSNR as extra |
| 4 | Occlusion ratio | paper (Supp D): Bézier or random rectangles | ours: ratio = masked person px / person px |
| 5 | Metrics | paper (Supp G): PSNR (MAX 255), SSIM, LPIPS VGG-16 | ours: also test LPIPS variants to explain ≈1 values |
| 6 | What "LORM+CrowdRefiner" scores | paper text: "3D refinement with CrowdRefiner"; Sec 3.3 only defines refinement as Eq 6 distillation into 3DGS | ours: (a) refine 24 renders → optimize 3DGS by Eq 6 → re-render 24 views → score |

## Training-mask defaults not in paper (crowdgs/occlusion.py `MaskConfig`)

- `min_ellipses = 1`
- `bezier_thickness_range = (20, 60)` px
- `ref_height = None` (no resolution scaling of ellipse axes)

## Eval-mask defaults not in paper (`EvalMaskConfig`)

- tolerance 0.02, rect aspect 0.5–2, 1–3 Bézier strokes inside person bbox.

## Step 2 — LORM training

| # | Item | Source | Decision |
|---|------|--------|----------|
| 1 | Trainable parts | paper (Fig 3a, §3.2, Supp F): LoRA r32 on MBHT only; DINOv2 (face crop), Sapiens, MLP, Gaussian decoder frozen (snowflake icons) | follow paper |
| 2 | Optimizer | paper (Supp F): AdamW, lr 1e-4, ~2000 iters | follow paper |
| 3 | SMPL-X params | paper (Fig 3b): one shared β θ ψ set for teacher and student; source image not stated | ours: estimate from I_full, share |
| 4 | Loss weights | paper (Eq 4): λ_rgb, λ_ssim not given | ours: both 1, MSE |
| 5 | LoRA targets/alpha | not in paper | ours: attn q/k/v/out + MLP, alpha 32 (via peft) |
| 6 | Training set size | paper (§4.1): 1,002 frontal HuGe100K images | follow paper |

## Step 3 — CrowdRefiner data (paper §4.1)

- 114 synthetic multi-person scenes from THuman2.1 meshes (91 train / 23 test), 126 hemisphere views each.
- Per view: R_gt = render of THuman meshes; R_coarse = render of Stage-1 LORM 3DGS; normal map from SMPL-X.
- NOT IN PAPER: which image LORM sees (ours, tentative: render the scene from a frontal view, crop each person as in inference), scene layout, hemisphere view distribution.

## Data locations / substitutions

- THuman2.1 scans: `data/THuman2.1` -> `/var/tmp/thomas/THuman2.1` (2,445 scans, `model/XXXX/{XXXX.obj, material0.jpeg, material0.mtl}`).
- THuman2.1 SMPL-X fits: Drive id 194s_b2y3wpp699XVc4KNaqD6Bb7T14JS (public, from the THuman README). Blocked by Drive quota on 2026-12-09.
- **LORM training data: DeepFashion-MultiModal replaces HuGe100K** (HuGe100K not obtainable). Ours. Paper uses 1,002 frontal HuGe100K images; we pick 1,002 from DF-MM full-body images (12,701 with manual parsing + keypoints; view tags: 2,795 `1_front`, 6,096 `4_full`). Background -> white via parsing mask. Non-commercial research license. Stored at `/var/tmp/thomas/DeepFashion-MultiModal`.
- DF-MM selection (`scripts/prepare_dfmm.py`, seed 0): view tag in {1_front, 4_full}; all 21 keypoints present; face label ≥0.5% of person; footwear present; person not cut at top/bottom. 8,246 candidates → 1,002 chosen. Output `/var/tmp/thomas/dfmm_lorm/{images,masks,selection.json}`, white background from parsing mask. Note: DeepFashion is mostly women's clothing (gender imbalance vs HuGe100K).

## Step 2 — first LORM run: A + P1 + V24 (started 2026-12-10)

- Data: 1,000 DF-MM images (2 of the 1,002 skipped: LHM pose estimator found ≠1 person).
- **A**: LoRA r32, alpha 32 on all 135 nn.Linear in the MBHT transformer (attn, FF, adaLN, cond proj); 15.42 M params.
- **P1**: crop from the clean full image (LHM preprocessing), occlusion (Supp A, white) applied on the crop; same crop + head bbox for teacher and student.
- **V24**: all 24 views every step, rendered/back-propagated in chunks of 8 (gradient = 24-view mean; checked: identical loss with chunk 4 vs 8).
- Canonical zero pose, betas from LHM pose estimator on the full image, 512x512 orbit renders (dist 3.0, focal 700).
- Memory measures (no change to the math): frozen Sapiens/DINOv2 in bf16 on GPU 1; bf16 autocast for the reconstruction; gradient checkpointing + token-chunked FF in the transformer. Peak 9.8 GB on GPU 0.
- Output: `/var/tmp/thomas/lorm_runs/A_P1_V24/` (log.jsonl, lora_*.pt every 500 steps, previews).

## Step 1 — Eval program (scripts/eval_thuman.py)

Verified facts:
- THuman2.1 SMPL-X fits = neutral model, `use_pca=False`, `flat_hand_mean=False`; vertices reproduce
  `mesh_smplx.obj` to 1e-7 (after × scale). LHM uses neutral + `flat_hand_mean=True`, so LHM hand
  pose = fit hand pose + `hands_mean{l,r}`; checked to 1e-6.
- Scan / scale vs fit SMPL-X mesh: alpha IoU 0.815 on subject 0005 (clothes, hair), overlay aligned.

Ours (not in paper):
| Item | Choice |
|---|---|
| Split | 500 eval ids, seed 0 (`data/thuman_split.json`); the other 1945 go to the refiner |
| Cameras | orbit around scan bbox center, dist 3.0, focal 700, 512², view 0 = body front (from global_orient) |
| GT render | unlit albedo (pytorch3d, ambient only), white background |
| Input view | view 0 rendered at 1024² (focal 1400, same FOV), since LHM crops to height 1024 |
| Table 1 mask | kind random (rect / Bézier), ratio ~ U(0.2, 0.6); per-subject seed (0, sid) |
| Table 2 masks | r20 / r40 / r60 (± 0.02 of person pixels), kind random |
| Crop | P1: box from the full person mask (largest connected component, drops scan specks) |
| Head bbox | VGGHead on the clean crop; head pixels from the occluded crop (same as LORM training) |
| Shape / pose | GT fit betas; rendered in the GT fit pose (global_orient, transl, expr padded to 100) |
| Metrics | PSNR full image + PSNR on (GT ∪ pred) mask, SSIM, LPIPS-VGG, silhouette IoU; mean over 24 views then subjects; also "novel" = views 1–23 |

## Step 3 — CrowdRefiner data (scripts/refiner_data.py, crowdgs/scenes.py)

Paper (§4.1): 114 multi-person scenes from THuman2.1 meshes "in diverse spatial configurations";
126 viewpoints on a hemisphere per scene; per view (1) GT scan render, (2) coarse render of the
Stage-1 LORM 3DGS, (3) SMPL-X normal map; 91 train / 23 test scenes.
Inconsistency in the paper: §4.3 says the 23 test scenes give 2,622 pairs = 114 per scene, not 126.

Ours (not in paper):
| Item | Choice |
|---|---|
| People | refiner split only (1945 ids, disjoint from the 500 eval ids); each id used once; 2–6 per scene |
| Layout | scans rotated to y-up (ids ≥ 0526 are z-up), feet on y = 0; facing +z (input camera) ± 45°; footprint boxes (+5 cm) must not overlap; area x ∈ ±1.2 m, z ∈ ±0.9 m |
| SMPL-X | GT fits moved with the same rigid map: go' = A·go, transl' = A(J0 + t) + b − J0 (checked: 4e-7 m) |
| Input photo | 1920×1080, focal 2000, eye height 1.6 m, looking at (scene center, 0.9 m), distance ≥ 6.5 m until everyone is in frame; people occlude each other naturally |
| LORM input | per person: P1 crop box from that person's own full silhouette; pixels not visible in the photo set to white; head bbox from the clean (isolated) crop; GT fit betas and pose; LORM = A_P1_V24 2000 it |
| Coarse 3DGS | every person's posed Gaussians concatenated and rasterised together (LHM's rasteriser) |
| Hemisphere | 7 elevations (0–60°, step 10) × 18 azimuths = 126; radius 4.0 m around (scene center, 0.9 m); focal 600; 512² (people ≈ 270 px; people at the edge can be cut) |
| GT render | unlit texture colour (pytorch3d, binned raster), per-person depth compositing, white background, RGBA |
| Normal map | SMPL-X vertex normals in OpenCV camera space, saved as (n·(1,−1,−1)+1)/2 (facing camera = (0.5,0.5,1)), black background |
| Split | scenes 0–90 train, 91–113 test (scene order is random) |
