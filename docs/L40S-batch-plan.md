# L40S batch read plan — corpus-wide 32B VLM sweep

## Goal

Run Qwen2.5-VL-32B over the full collected corpus (420 Surrey PLR PDFs +
100 NCDOT goldens) on an L40S (48 GB), compare to the existing 7B reads,
and bank findings that inform future detection prompts and routing.

## Why a 32B on 48 GB helps (and where it won't)

| axis | 7B on 8 GB (current) | 32B on 48 GB (L40S) | impact |
|------|----------------------|----------------------|--------|
| glyph resolution | --max-side 1536 (VRAM ceiling) | --max-side 2560 | small rotated DMS labels |
| parallelism | --parallel 1 (segfault otherwise) | --parallel 4 | 4× throughput |
| lot counting (routing) | over/under-counts on dense sheets | better reasoning | routing accuracy |
| area reading (goldens) | 7B hallucinates sequences on list prompts | 32B resists | blind goldens |
| dense-sheet failures | 4 NCDOT sheets < 0.2 recall | 32B may recover them | reader envelope |
| capture / pose | no change | no change | CPU-only, GPU-independent |

## Instance setup (one-time, ~30 min)

### 1. Provision

- **Provisioned:** shadeform L40S, 48 GiB VRAM, 60 GiB RAM, 20 CPUs,
  250 GB SSD, $1.72/hr. Ready in ~3 min.
- OS: Ubuntu (confirm version on first boot).
- Disk: 250 GB (plenty — model 19 GB + corpus 4.3 GB + tiles 3.4 GB +
  llama.cpp build 2.5 GB + deps 1 GB + OS 5 GB = ~35 GB used, ~215 GB free).

### 2. Build llama.cpp with CUDA

```bash
# L40S = Ada architecture = compute capability 8.9
sudo apt-get update && sudo apt-get install -y build-essential cmake git libcurl4-openssl-dev
nvidia-smi --query-gpu=compute_cap --format=csv,noheader   # confirm 8.9
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release -j"$(nproc)"
```

### 3. Download the 32B model + projector (~20 GB)

```bash
mkdir -p ~/models/qwen2.5-vl-32b
cd ~/models/qwen2.5-vl-32b
# Q4_K_M quantization (~18 GB) + F16 vision projector (~1.3 GB)
curl -fL -C - -o Qwen2.5-VL-32B-Instruct-Q4_K_M.gguf \
  "https://huggingface.co/unsloth/Qwen2.5-VL-32B-Instruct-GGUF/resolve/main/Qwen2.5-VL-32B-Instruct-Q4_K_M.gguf"
curl -fL -C - -o mmproj-F16.gguf \
  "https://huggingface.co/unsloth/Qwen2.5-VL-32B-Instruct-GGUF/resolve/main/mmproj-F16.gguf"
```

### 4. Serve script

```bash
#!/usr/bin/env bash
# serve_vl32.sh - Qwen2.5-VL-32B on L40S (48 GB)
set -euo pipefail
BIN="$HOME/llama.cpp/build/bin/llama-server"
DIR="$HOME/models/qwen2.5-vl-32b"
MODEL="$DIR/Qwen2.5-VL-32B-Instruct-Q4_K_M.gguf"
MMPROJ="$DIR/mmproj-F16.gguf"
LOG="$HOME/llama_vl32.log"
echo "starting Qwen2.5-VL-32B on :8080 -> $LOG"
exec "$BIN" \
  -m "$MODEL" --mmproj "$MMPROJ" \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 -fa on \
  --parallel 4 --cache-ram 0 \
  -c 8192 \
  -lv 1 \
  >"$LOG" 2>&1
```

Launch:
```bash
pkill -f llama-server; sleep 2
nohup bash serve_vl32.sh >/dev/null 2>&1 &
tail -f ~/llama_vl32.log   # wait for "server is listening"
curl -s localhost:8080/v1/models | grep -o '"id":"[^"]*"'
```

**VRAM budget (48 GB):**
- 32B Q4_K_M: ~20 GB (model weights)
- 4× KV cache at -c 8192: ~8 GB
- 4× image-decode activations at 2560px: ~16 GB
- Headroom: ~4 GB
- Total: ~48 GB → tight but feasible. If OOM, drop to `--parallel 2` or
  `--max-side 2048`.

### 5. Stage the corpus

```bash
# On the L40S instance:
git clone <plat2json repo> ~/plat2json && cd ~/plat2json
pip install -r requirements.txt

# Copy the corpus PDFs (690 MB) from local:
# (run from local machine)
rsync -avz --progress corpus/surrey_plr/ user@l40s:~/plat2json/corpus/surrey_plr/

# The NCDOT goldens are already in the repo (100 .key_*.json files).
# The NCDOT source PDFs are NOT in the repo (URL-only manifest);
# re-fetch via:
python eval/queue/ncdot_harvest.py   # or skip NCDOT for the first pass
```

## Batch job design

### Phase 1: Surrey PLR corpus (408 site-plan pages, ~3–4 hr at 4× parallel)

**What to read per page:** lot numbers + areas (the golden-building read).
This is the highest-value read — it produces blind printed-areas goldens
for every corpus case, which the extraction pipeline needs.

**Protocol:** the grid single-answer crop approach (one crop per lot, not a
list prompt — the 7B hallucinates list prompts; the 32B may resist, but
single-answer is the proven protocol). The crop schedule comes from:

1. **Text-layer position detection** (PyMuPDF `get_text("words")` → 1-3 digit
   tokens → lot-number candidates). Cheap, works on vector pages.
2. **VLM confirmation** (one crop per candidate, asking for lot+area pair).

**Script (new, ~100 lines):** `eval/queue/l40s_batch.py`

```
For each fetched PDF with site_pages:
  For each site page (skip page 0 = report cover):
    1. Render at 300 dpi (RGB)
    2. Extract text-layer word bboxes → lot-number candidates (1-3 digit tokens, h > 12px)
    3. For each candidate, crop a 240×100 px window around it
    4. Send to VLM: "lot number + area beneath it" (single-answer prompt)
    5. Parse JSON response, filter (1 ≤ lot ≤ 100, 100 ≤ area ≤ 50000 m²)
    6. Grid interpolation: probe gaps between known lots
    7. Write per-page result: {app, page, lots: [{lot, area_m2, pos}]}
  Write per-app result to corpus/surrey_plr/PLR_{app}.reads.json
```

**Expected output:** ~50 blind printed-areas goldens (one per report with
site-plan pages), each with lot numbers + areas. These replace the interim
fabric-derived EPP50321 golden and provide goldens for all future extraction
cases.

### Phase 2: NCDOT re-read (100 sheets, ~2–3 hr)

**What to read:** bearings + distances (the R1 read, same as the existing
7B reads). This gives a direct 7B-vs-32B comparison on the scored axis.

**Protocol:** the existing `prep_plan.py` → `vlm_read.py` pipeline, unchanged.
Just point `--url` at the 32B server and bump `--max-side` to 2560.

```bash
# For each NCDOT sheet (re-fetch source PDFs first):
python eval/harness/prep_plan.py <pdf> <slug> --tile 1100 --overlap 200
python eval/harness/vlm_read.py <slug> --url http://localhost:8080 \
    --workers 4 --max-side 2560 --prompt-file eval/read_prompt_local.txt
python eval/score/score_run.py <slug> --gt eval/goldens/<slug>.key_*.json
```

**Expected output:** 100 scored reads (bearing recall, distance recall) with
the 32B, directly comparable to the existing 7B results in
`eval/results/RESULTS.md`.

### Phase 3: 7B-vs-32B comparison + findings

**Script (new, ~50 lines):** `eval/queue/l40s_compare.py`

```
For each NCDOT sheet:
  Load 7B score (from eval/results/ or re-score the committed reads)
  Load 32B score (from Phase 2)
  Report: per-sheet bearing recall delta, distance recall delta
  Flag: sheets where 32B recovered (7B < 0.5, 32B > 0.7)
  Flag: sheets where 32B regressed (7B > 0.7, 32B < 0.5)
```

**The findings that matter:**
1. **Did the 32B recover the 4 dense-sheet failures?** (7B recall < 0.2)
   → If yes, the failure is capability (model size). If no, it's the
   prompt or the tile resolution.
2. **Did the 32B improve lot counting?** (LMP52538: 7B said 5/18, Claude
   said 2) → If 32B says 2, routing can rely on the VLM count directly.
3. **Did the 32B resist list-prompt hallucination?** (0138 p15: 7B
   hallucinated 406 m² for every lot from 28 onward) → If 32B resists,
   the grid single-answer protocol can be simplified to a single list
   prompt (10× faster).
4. **What's the resolution envelope?** (32B at 512px vs 7B at 1536px)
   → If 32B at 512px matches 7B at 1536px, the production 7B can trade
   resolution for throughput.

## Cost estimate

| item | time | cost |
|------|------|------|
| Instance setup (build + download) | 30 min | $0.75 |
| Phase 1 (Surrey, 408 pages × ~30 crops × 4× parallel) | 3 hr | $4.50 |
| Phase 2 (NCDOT, 100 sheets × ~20 tiles × 4× parallel) | 2 hr | $3.00 |
| Phase 3 (comparison + report) | 15 min | $0.25 |
| **total** | **~6 hr** | **~$8.50** |

## Deliverables

1. **~50 blind printed-areas goldens** for the Surrey corpus
   (`eval/goldens/plr_*.printed_areas.json`) — replaces the interim
   EPP50321 golden, provides goldens for all future extraction cases.
2. **100 NCDOT 32B scored reads** — directly comparable to the 7B results.
3. **A findings report** (`eval/results/l40s_32b_findings.md`):
   - 7B vs 32B recall table (per-sheet and macro)
   - Dense-sheet recovery analysis
   - Lot-counting accuracy
   - List-prompt hallucination resistance
   - Resolution envelope
   - Prompt-tuning recommendations for the production 7B

## Risks

- **VRAM OOM at --parallel 4.** The 32B + 4× image activations may exceed
  48 GB. Mitigation: drop to `--parallel 2` or `--max-side 2048`. The
  skill's lesson: image-activation spikes, not KV cache, are the binding
  constraint. Monitor `nvidia-smi` during the first batch.
- **32B is NOT a reasoning model.** It reads better but may still
  hallucinate list prompts. The grid single-answer protocol is the safe
  default; only relax to list prompts if Phase 1 confirms resistance.
- **NCDOT source PDFs need re-fetching.** They're not in the repo
  (URL-only manifest). The `ncdot_harvest.py` script re-fetches them, but
  URLs may have changed. If fetch fails, Phase 2 is limited to the 2
  committed reads (`blm_ms52a`, `glo_t28nr71w`).
- **The findings may be negative.** If the 32B doesn't recover the dense
  sheets, the bottleneck is prompt/tile design, not model size. That's
  still a useful finding (don't spend on bigger GPUs; invest in prompt
  engineering).

## Findings (2026-07-19)

### NVIDIA NIM qwen3.5-397b-a17b — WORKS, rate-limited

The 397B MoE (17B active) on NVIDIA's endpoint is the only model that
reliably reads individual lot areas from a single list prompt. Tested:
- EPP50321 p11: 32 lots with varied areas (630-1154 m²) in one call
- LMP52538 lot count: correctly answered 2 (7B said 5, text layer said 8)
- 9 blind goldens banked before the endpoint rate-limited

The endpoint (integrate.api.nvidia.com) rate-limits hard after ~20-30
rapid calls. Text-only calls also time out during the cooldown. Recovery
time: unknown (did not recover within 30 min). Free developer credits
may be exhausted or rate-quota based.

### RunPod A100 80GB + Qwen2.5-VL-32B Q4_K_M — DOES NOT WORK for area reading

Built llama.cpp with CUDA (arch 80), downloaded the 32B Q4_K_M (~19 GB),
served on the A100. Context size issue: model defaults to n_ctx=4096;
`-c 8192` failed silently (server hung on load); `-c 6144` worked.

The 32B Q4_K_M **hallucinates area values** just like the 7B:
- Full page at 1600px: 66 lots all at 930.0 m²
- Half-page crop at 1600px: 22 lots all at 14.9 m²
- It reads the FIRST lot's area and repeats it for every subsequent lot

This is a model capability limit, not a resolution or context limit.
The 32B Q4_K_M quantization may degrade reading precision. The 397B
(a much larger MoE) succeeds because of its larger active parameters,
not because of the GPU it runs on.

### What the A100 IS useful for

The 32B on the A100 correctly identifies images as subdivision plans
(YES/NO) and counts lots (the lot-count question works). It's the
fine-grained area *reading* that fails. The A100 would be useful for:
- Running the CPU-bound capture + pose pipeline (plat2json + face_check
  + fabric_compare) in parallel across the corpus
- Serving the 7B at full resolution (the 7B works on workstation-lewis
  but is VRAM-limited to 1536px; the A100 has no such limit)
- But neither justifies the $1.72/hr cost vs the free workstation-lewis

### Conclusions

1. **The NVIDIA 397B endpoint is the right tool for area reading.**
   Need to solve the rate-limit/credits issue. Google/NVIDIA developer
   benefits may include more credits.
2. **The 32B Q4_K_M is not sufficient for area reading.** Don't invest
   more time in this model for this task. A 72B or the 397B at higher
   precision (Q8/f16) might work, but the cost/complexity isn't worth
   it when the 397B endpoint is free.
3. **The 7B grid protocol (workstation-lewis) remains the production
   fallback.** Proven on 0138 p15 (36 lots). Slow (~45 min/golden) but
   free and reliable.
4. **A local 16 GB GPU (future 5060) would run the 7B at full resolution
   with --parallel 2**, which would 2-3× the grid protocol throughput.
   Not a capability change, just a speedup.

## Sequencing

1. Provision + build + download (~30 min)
2. Serve + smoke test (one page, one crop) — confirm VRAM fits
3. Phase 1 (Surrey goldens) — highest value, runs first
4. Phase 2 (NCDOT re-read) — runs second, needs source PDFs
5. Phase 3 (comparison + report) — runs last, ~15 min
6. Tear down instance

Total wall time: ~6 hours. Can run unattended once the serve script is
verified.
