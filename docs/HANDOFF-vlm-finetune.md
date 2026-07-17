# plat2json — VLM Fine-Tune Handoff

**Repo:** https://github.com/KevinGriffin-new/plat2json
**Subject:** Whether/when/how to fine-tune the local Qwen2.5-VL label reader, per the "task-specific local model in under a day" recipe (25 hand examples → ~10k synthetic → LoRA → quantize).

---

## Current state (as of 2026-07-15)

- Label reading is done by **Qwen2.5-VL-7B (Q4_K_M)** served via llama.cpp on an **RTX 4060 (8 GB)**. See `LOCAL_VLM_READER.md`.
- Baseline on `glo_albany_t28nr71w` vs field-note key: **7B: 13/21 bearings, 7/9 distances. 3B: 0/21, 0/9** (can't resolve small rotated DMS text).
- **Validated lever:** full-resolution tiling (`prep_plan.py --tile 1100 --overlap 200 --tiles-only`) lifted bearings on the Boise vector plat from **19/48 → 36/48 (40% → 75%)**. Misses are glyph-sharpness-limited, not knowledge-limited.
- Eval infrastructure already exists: `eval/harness/vlm_read.py`, committed goldens, `score_run.py`. This is the hard part of any fine-tune loop, and it's done.

---

## ⛔ Decision gate: do NOT fine-tune yet

Fine-tuning does not teach a model to read pixels that aren't there. The current failure mode is resolution, and cheap zero-shot levers are not exhausted. Pursue fine-tuning **only when ALL of the following hold**:

1. **Full-res tiling is the default** for quality runs (`--tile 1100 --overlap 200`) and has been run across the full golden set, not just one sheet.
2. **Ignore-list / post-filter is hardened** (M.S. / lode-name / A.P. labels no longer tagged as bearings) and prompt iterations have plateaued.
3. **Recall has plateaued below target** — concretely: bearings still **< ~90%** on the golden set after (1) and (2), with misses that a human can read from the same tile (i.e., legible glyphs the model gets wrong — a capability gap, not an image-quality gap).
4. **Traverse-closure checking can't paper over the remainder** — closure + curve-table cross-checks are the correctness gate; if they catch the stragglers, zero-shot is good enough.

If misses are illegible even to a human at tile resolution, that's an imaging problem (DPI, tiling), not a training problem. Stop and fix imaging.

---

## ✅ The plan, when the gate opens

### Why this project is unusually well-suited to the recipe

The standard recipe needs a teacher model to expand 25 hand examples to ~10k synthetic. **We can skip the teacher entirely:** plat labels are renderable with programmatically perfect ground truth. No distillation, no label noise.

### Phase 1 — Synthetic data renderer (`synth_tiles.py`, new)

Generate training tiles that mimic plat label crops:

- Render DMS bearings (`N 37°25'10" E` and variants: quadrant styles, azimuths, missing seconds) and distances (ft/ch/m, decimal styles) using PIL/matplotlib.
- Randomize: **rotation (full 360°, aligned to a fake course line)**, font (engineering/Leroy-style + a few serif/hand-adjacent fonts), size (bias small — that's where the 7B fails and the 3B dies), stroke weight.
- Composite over plausible backgrounds: linework crossings, hatching, adjacent labels, paper texture; add scan noise, blur, JPEG artifacts, slight skew for raster-plat realism.
- Output: image + JSON target matching the exact schema `vlm_read.py` expects (so train and inference prompts/formats are identical — **format mismatch between training and the serving prompt is the classic failure here**).
- Volume: ~10k pairs. Seed everything for reproducibility.
- Also curate the **25–100 real hand-labeled crops** from existing goldens as a held-out real-world validation set. **Never train on the goldens used by `score_run.py`** — that's the final exam.

### Phase 2 — LoRA fine-tune

- **Primary target: Qwen2.5-VL-3B**, not the 7B. Goal: close the 0/21 → 13/21 gap and produce a *faster, lighter* reader with VRAM headroom for bigger tiles on the 4060. Stretch: 3B-tuned ≥ 7B-stock.
- Tooling: **Unsloth** (has Qwen2.5-VL support) or axolotl. LoRA on vision + language projector as supported; start rank 16–32, ~2–4 epochs per the recipe, watch the real-crop validation set for overfit to synthetic style.
- **Hardware: rent, don't fight the 4060.** VLM training is far hungrier than inference; 3B QLoRA is borderline on 8 GB, 7B is a non-starter. Rent a 24 GB RTX 4090:
  - RunPod ~$0.34–0.69/hr (stable, 99% SLA tier) or Vast.ai ~$0.09–0.59/hr (spot, can be reclaimed on 15s notice — **checkpoint every N steps**).
  - Expected run: 2–6 hrs → total cost a few dollars. Check live rates at deploy time; they move constantly.
  - Workflow: rsync synthetic dataset up → train → pull the LoRA adapter back down.

### Phase 3 — Quantize + wire in

- Merge adapter, convert to GGUF, quantize Q4_K_M, serve via the existing `serve_vl.sh` pattern (keep `--mmproj` — lesson #1 in LOCAL_VLM_READER.md).
- Respect the tuned 8 GB constraints: `--parallel 1`, `--workers 1`, `-c 4096`, `--max-side 1536` (activation spikes, not KV cache, are the binding constraint).

### Phase 4 — Score it (already built)

- Run the standard harness: `vlm_read.py` → `score_run.py` against committed goldens on **both** test plats (BLM raster + Boise vector).
- **Ship criteria:** tuned 3B beats stock 3B by a wide margin AND (≥ stock 7B recall OR ≥2× faster at comparable recall). Report the same bearings/distances table format used in LOCAL_VLM_READER.md.
- If tuned 3B underperforms, fall back to tuning the 7B on the rented card (inference still fits on the 4060).

---

## Non-goals

- No cloud inference dependency — the reader stays local/offline.
- No training on `score_run.py` goldens.
- No new schema — output contract stays identical to the current `_vlm_reads.json`.
