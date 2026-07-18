# Plan — next work items (as of 2026-07-17, post-iteration 34)

Written for external review. Reviewer has repo access: current state is
STATUS.md iterations 29–34 (newest-first block at mid-file); the corpus queue
and its history live in STATUS.md "Next:" lines. Branch `feat/pdf-driven-482`,
through commit `227df7e`.

**Where we stand in one paragraph:** the dimension-read route is proven on the
certified-survey document class — BCP33476 p15 (PLR 7914-0142) closes both
subject blocks survey-grade from blind local-VLM reads with automatic
association (`subject_rings.py` → `cogo_gate.py`: Block A 1.2 mm / 1:164,234,
area −0.10%; Block B 11.3 mm / 1:11,815, area exact). The raster-capture route
got its rotation bug fixed (iter 29; EPP27233 25→33 lots) and 0125's plan was
identified as EPP60196 by area-multiset retrieval (iter 30). Items below are
ordered by dependency and value, not strictly by the old queue order.

---

## Item 1 — Fabric pose for BCP33476 p15: identity adjudication

**Goal:** turn "the geometry closes" into "these are parcels X, Y of plan
BCP33476 at position P" — the extraction-regime endgame for the new document
class.

**Inputs:** the two closed COGO rings from `cogo_gate.py` (need a `--out`
that emits the traversed rings as polygons — currently the tool only prints);
the banked 254-parcel snapshot
`corpus/surrey_plr/PLR_7914-0142-00.p15.fabric.BCP33476.json` (gitignored;
refetchable via `fabric_providers.fetch_parcelmap_bc("BCP33476")`).

**Plan:**
1. Add `--out rings_closed.json` to `cogo_gate.py` emitting the
   closure-adjusted ring polygons (compass-rule-distribute the residual
   misclosure before emitting — 1.2 mm / 11.3 mm spread over the courses).
2. Fit the pose with the existing `fabric_compare.py` shape-anchor machinery
   if feasible (it expects plan-JSON faces; adapter needed), else a small
   direct fit: the subject is 2 rings vs 254 fabric parcels — ICP is
   overkill; centroid + rotation from the street grid (rot prior 0, the
   sheet's azimuths are grid azimuths) leaves only translation, which the
   two block areas pin nearly uniquely (2360 m² is the largest parcel-scale
   feature in the neighbourhood; note the fabric's max parcel is 1675 m² —
   see Risk 1).
3. Score: per-ring IoU vs candidate fabric parcels + centroid distances.
   Report identity as face→PID.

**Risk 1 (known, important):** the fabric has NO parcel matching Block A/B —
the 2014 rezoning consolidation is registered under a *different* plan (the
254-parcel BCP33476 fetch has max area 1675 m², no 2360 m²). Identity must
rest on the CONTEXT lots the sheet draws (118, 121–130). Mitigation: fetch a
bbox context snapshot around the site (Douglas / 174 St / 1A–2 Ave;
`fetch_parcelmap_bc_bbox`) and adjudicate: (a) which current-fabric parcels
occupy the Block A/B footprint (tells us the successor plan number — a free
finding), (b) pose consensus from the context lots. The skill warns
subject-only fabric turns solvable registrations into ties — the context IS
the disambiguator here.

**Acceptance:** pose with ≥4 context-lot consensus, RMS ≤ ~1 m
(fabric grade); Block A/B footprint parcels identified with their current
plan number; result + provenance banked next to the snapshot.

## Item 2 — Promote the closure/area gate into the LS_IMPORTPLAN path

**Goal:** make the gate a standing contract stage, not a session tool. Per
the skill: the gate belongs between plan-JSON and any import; nothing should
be drawn that hasn't passed it.

**Plan:**
1. `cogo_gate.py` grows a plan-JSON emitter for gated rings (`lines` +
   provenance block with per-ring closure/area verdicts), matching the
   contract shape `LS_IMPORTPLAN` deserializes
   (`Vec<(f64,f64,f64,f64,String)>` — see the skill's cross-repo contract
   warnings; the assoc-v1 drift shipped silently for lack of a consumer
   test).
2. Add a **verbatim-output consumer test** in the opencad-landsurvey-plugin
   repo (fixture = this session's BCP33476 gated output). This is the rule
   the contract has already broken once; do not skip it.
3. Wire a `--gate` convenience into the eval harness so corpus runs report
   PASS / FLAGGED / NOT-READ per ring (the honest-coverage table the skill
   requires).

**Acceptance:** gated plan-JSON imports losslessly in OCS landsurvey
(round-trip test green, the iter-2026-07-14 harness); consumer fixture
committed in the plugin repo; a FLAGGED ring (Block B pre-fix state is a
good frozen fixture) is verifiably refused.

## Item 3 — 0125 / EPP60196 blind printed-areas golden

**Goal:** discharge the debt from iteration 30 — the retrieval used a
human-read multiset; extraction-case use requires the blind instrument
(golden-blindness discipline).

**Plan:**
1. Faces are unavailable (dash-dot capture disease, iter 30), so per-face
   crops are out. Use the grid single-answer protocol: overlapping crops
   sized ~2 stalls, ask lot number + area of the CENTRAL parcel only,
   dedupe by lot number, majority on conflicts, band-filter areas
   (150–6000 m²), bank raw responses. This is the epp27233_read.py pattern
   minus faces; p27 (the same drawing filed twice) provides a free second
   blind pass for cross-checking.
2. Score against the EPP60196 fabric areas (39 parcels) — expect the
   28/30-grade match to become ~34–36/36 with per-lot ids.
3. Bank as `eval/goldens/epp60196.printed_areas.json` with provenance;
   mark the 3 phase-II-drifted parcels explicitly.

**Acceptance:** ≥90% of the 36 proposal lots read blind with areas matching
fabric within 2% (drift lots excluded and listed); raw responses banked;
memory + manifest updated.

## Item 4 — Dash-dot capture mechanism (unblocks 0138 p15 and the drift regime)

**Goal:** proposal drawings draw proposed lots dash-dot; the component
filter drops the dashes, so drift-regime sheets (0125 p16: 20 faces;
0138 p15, the ~50-lot CitiWest layout) can't close faces.

**Plan (sketch — this is the largest item):**
1. Extend `dash_trains` (plat2json.py) to dash-DOT patterns: the current
   gate expects uniform dash spacing; dash-dot alternates long-short-long.
   Generalize the spacing test to periodic patterns with 2-element periods
   (autocorrelation of gap sequence rather than variance of gaps).
2. The 0125 p16 stalls give a labelled testbed: 36 lots whose areas are
   known from the EPP60196 fabric (item 3's golden makes this a scored
   corpus case, closing the loop).
3. Watch the easement-shadow filter interaction (dash-dot SRW lines vs
   dash-dot lot lines — on proposal sheets BOTH exist; the shadow filter
   keys on parallel-to-traced-line, which still discriminates).
4. Tombstone rule applies: if a variant gains dash-dot lots but breaks a
   previously-closed sheet, revert fully and record cost in-code.

**Acceptance:** 0125 p16 closes ≥25/36 stall faces (vs 20 total faces
today); EPP27233 and 482 regression suites unchanged; then run 0138 p15
end-to-end as the second drift case.

## Item 5 — Year-scale probe (corpus expansion)

**Goal:** extend the Surrey PLR corpus beyond 7914-0100..0145; find more
registered-plan schedules and (the real prize) a full phase-plan sheet for
the 254-lot-scale test that iteration 31 showed BCP33476's PLR doesn't
contain.

**Plan:**
1. Probe 7914-0146+ until the sequential-hit rate collapses, then other
   years (79YY pattern; `plr_sweep.py probe`).
2. Classify → orient → plannum with the existing stages. Apply the
   iter-28 lesson: re-check OLD positives when criteria change, and the
   iter-29 lesson: rotated pages now capture correctly, so classifier
   positives on rotated pages are newly viable.
3. Fabric-validate every plan-number read immediately (iter 22/30 rule);
   route 0-hit reads to fingerprint retrieval, not re-reading.
4. Each new registered-plan schedule joins the extraction queue; each
   certified survey joins the dimension-read queue (document class decides
   the route — iter 31's taxonomy).

**Acceptance:** manifest grows with honest per-stage attrition numbers; at
least one new extraction case identified; any 100+ lot schedule found gets
flagged as the scale-test candidate.

## Sequencing & effort

| Order | Item | Depends on | Size |
|---|---|---|---|
| 1 | Fabric pose (BCP33476 identity) | nothing | S–M |
| 2 | Gate into LS_IMPORTPLAN path | 1 (emitter) | M |
| 3 | 0125 blind golden | lewis reader up | M |
| 4 | Dash-dot mechanism | 3 (scored testbed) | L |
| 5 | Year-scale probe | nothing (parallelizable) | M, mostly waiting |

Items 1→2 are one thread (the BCP33476 case to completion); 3→4 are a second
thread (the drift-regime unblock); 5 is background fill that feeds both.
Paper revision (docs/paper-outline.md) stays parked until 1–4 land: iterations
29–34 add material for §4 (capture diseases), §5 (association/gates — the
closure-minimization result is likely a headline), and §10 (corpus).

## Standing risks / review questions

1. **Closure-min association at scale:** the permutation search is bounded
   (1.5M combos) and was cap-regressed once already (obs #195). On sheets
   with 20+ courses per ring it will exceed any cap — the planned fallback
   is greedy, which silently degrades. Better: branch-and-bound on partial
   misclosure, or Hungarian-style assignment on a linearized cost. Reviewer
   opinion welcome on whether to invest now or when a big ring first hits.
2. **Split-course pairs raise false-pairing risk** on value-dense sheets
   (many labels ⇒ many sums gate). Currently mitigated only by closure-min.
   A pairing prior (labels must be adjacent along the course — needs label
   positions, which vlm_read doesn't bank) is the principled fix; is it
   worth adding position capture to the read protocol now?
3. **Compass-rule adjustment (item 1.1) changes emitted geometry** — the
   gate then validates pre-adjustment closure but ships adjusted rings.
   Provenance must record both. Any objection to adjusting at all (vs
   shipping raw traverses with residuals)?
4. **The 359-truncation heal** (`cogo_gate.py`) is sheet-family-specific
   (azimuth plans). On quadrant-bearing sheets (N 37°25'10" E) the parser
   needs the quadrant branch — currently absent from cogo_gate (the eval
   harness has it). Port before the next imperial sheet.
