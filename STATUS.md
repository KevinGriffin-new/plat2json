# Plan-label OCR — pipeline status (EPP12345 sample)

> **SUPERSEDED (2026-07): the "unsolved OCR" conclusion below is stale.**
> Label reading — including rotated DMS bearings — is solved by the local VLM
> reader: per-sheet **median bearing recall 0.95** (mean 0.87) on the 100-sheet
> NCDOT corpus, quadrant-tolerant scoring; see
> [`eval/results/RESULTS.md`](eval/results/RESULTS.md) (cite the macro,
> per-sheet figures). Four dense sheets remain as scoped reader work.
> This file stays as the record of the classical-OCR iterations 1–14 and why
> they failed. The open problem is no longer reading; it is
> **label→segment association** (joining read values to extracted geometry)
> and downstream COGO reconstruction with a traverse-closure self-check.

Goal: read the *authoritative* labels (bearings, distances, curve `r=`/`a=`,
areas, lot/plan IDs) off an LTSA vector plat, so geometry can be **COGO-
reconstructed from the published numbers** (exact) rather than traced from
flattened linework (approximate). Validated downstream against licensed-tool
ground truth — never against student artifacts.

## Source characterization (`E_SUBDIVISION_PLAN_S_67_LTA_2018-07-17.pdf`)
- **Pure vector, no raster** (0 images). 167 KB.
- **25,199 line segments, 0 curves** — every arc is flattened to short segments.
- **94 chars of real text** — all labels are *stroked glyphs*, not a text layer.
- Implication: edge detection is moot (we already have exact edges); the work is
  semantic reconstruction + reading stroked text.

## Iterations & findings
1. **Tesseract, horizontal** — prose/title excellent; `°'"` → replacement chars;
   rotated labels missed. (`plat_ocr.py`)
2. **Vector stroke-clustering + PCA deskew** — failed: fragments labels (char
   spacing varies, linework interleaved). (`deskew_labels.py`)
3. **cv2 morphology text-detection** — detects text regions, but fragments at
   word/sub-word level; line-overlap hurts. (`detect_cv.py`)
4. **EasyOCR / CRAFT, full render** — prose now whole strings; rotated geometry
   labels still fragmented (`r=65`, `a=14.` as `0=14.`). (`run_easyocr.py`)
5. **Vector linework removal → EasyOCR** — CURRENT BEST. Erase boundary/road/arc
   lines via the exact vectors, then OCR the clean raster:
   distances/areas/arc-lengths read reliably; rotated DMS bearings still partial.
   (`linefree_easyocr.py`, image `_plat_linefree.png`)

## What reads reliably now
Prose notes, title/plan IDs, **distances** (`152.306`, `43.443`, …), **areas**
(`929.9 m2`), **curve arc-lengths** (`a=12.778`).

## Remaining hard piece
**Rotated degree-minute-second bearings** (`57°15'51"`): steep arbitrary angles,
multi-token (deg/min/sec spread along the line), `°'"` symbols. Learned-detector
rotation handling (90/180/270 + CRAFT) does not rectify arbitrary angles.

## Iteration 6 — geometry-guided per-segment deskew (`geo_deskew.py`)
Drove deskew from long vector segments (raster CCs can't isolate edges — the
boundary is one connected blob). Result: the **deskew mechanism is proven** (the
straight title-box border lines rectify to perfect horizontal in
`_plat_strips.png`), BUT a wide band along each line grabs *neighboring* labels
at other angles — so the property-line bearings stay jumbled. The unsolved core
is **label-to-segment association** on a dense sheet, not the rotation math.

## Iteration 7–13 — geometry export + arc fitting + curve-label OCR
- **Geometry export WORKS** (`epp12345_plan.json`): skeletonize the linework-free
  raster → Hough → vector segments → real-meter, north-up plan JSON drawn by
  `LS_IMPORTPLAN`. The parcel (boundary, roads, cul-de-sac) reconstructs cleanly.
- **Arc fitting WORKS** (`fit_arcs.py` → `epp12345_plan_arcs.json`): chain segments,
  circle-fit → the cul-de-sac becomes true arcs with radii (~15.4 m) matching the
  published `r=15.500`. Big gentle road curve stays polyline (low curvature).
- **Curve-label OCR does NOT converge** (`curve_ocr.py`): arc geometry targets the
  crop (the `r=`/`a=` label IS in it), but fragmented arcs give an off deskew
  angle and neighbor-label clutter defeats reading; angle-sweep got 1 mangled read.

## Honest conclusion
Geometry extraction + drawing + arc fitting is a real, usable result. Automated
label OCR (bearings AND curve `r=`/`a=`) is a genuine document-AI research problem
that resisted ~6 approaches; per-iteration returns have gone flat. Recommend
**banking the geometry pipeline** and treating label OCR as a separate scoped
effort (fine-tuned detector, or vector-glyph matching against the LTSA strokefont,
or a human-in-the-loop read of the ~3 distinct curve radii to snap/refine arcs).

## Iteration 14 — arc refine with human-read curve table (`arc_refine.py`)
Curve table (human-read): r=15.000/a=12.778, 15.000/13.468, 6.000/7.234,
15.500/20.915, 65.500/14.400, 65.500/29.047. Snapped fitted radii to these and
**validated computed arc length vs published a=**. Result: lengths off 3–18 m,
9 arcs instead of 6 — the curved regions fragment into multiple Hough chains, so
no chain holds a whole arc. The validation harness works (it numerically catches
the bad reconstruction); the blocker is upstream curve extraction.

## FINAL STATE / where to resume
Bankable & working: LandSurvey OpenCAD plugin; PDF->CAD **geometry** pipeline
(parcel drawn in CAD); cul-de-sac as approximate arcs; the curve table; a
length-validation harness. Blocked (scoped future work, NOT quick tweaks):
1. **Clean arc reconstruction** — needs skeleton path-tracing (ordered per-curve
   polylines) so whole arcs fit + validate against the curve table.
2. **Automated label OCR** — separate document-AI effort (fine-tuned detector or
   vector-glyph matching vs the LTSA strokefont).
Artifacts: epp12345_plan.json (lines), _plan_arcs.json (approx arcs),
_plan_final.json (snapped, not yet validated). Draw any via LS_IMPORTPLAN.

## (superseded) earlier next-step note — detector-box → deskew → Tesseract (hybrid)
Sidestep line-association: use CRAFT/EasyOCR *detection* to get one oriented box
per label (with the label's own angle), crop that box from the **linework-free**
raster, rotate by the box's own angle, and recognize with **Tesseract** (best on
clean horizontal text). The label's own orientation is the deskew angle — no line
needed. Then classify (DMS/decimal/`r=`/`a=`) + `°'"` post-processing, associate
to the nearest parallel segment for COGO, and traverse-close to validate.

## Validation
COGO-close the traverse from the read bearings/distances (self-check on
misclosure, like the FARM-A fixture); confirm against MicroSurvey/Civil 3D.

## Environment
`fitz` (PyMuPDF), `opencv-python` 4.13, `pytesseract` 0.3.13 + Tesseract 5.5.0,
`easyocr` 1.7.2 + `torch` 2.12 (CPU). Scripts + `_plat_*.png` artifacts here.

## Iteration 15 — overlay harness + collinear chain merging (2026-07-15)
`overlay_check.py` registers any plan-JSON (or an OCS-plotted vector PDF) back
onto the source page and scores it: recon->ink chamfer, `recon_on_ink_pct`,
`linework_covered_pct` (ROI-scoped, text-filtered denominator), `--miss` map +
per-component attribution. Verified to 0.07 px against the known plot-scale
transform on 482.pdf sheet 2.

First harness-driven finding: the front-end's dominant loss was NOT
Otsu/skeleton fragmentation — it was `trace_polylines` min_len (~202 px)
discarding chains that junctions/ticks chopped short. Fix: `merge_collinear`
(good-continuation re-join across junctions, then the length cut judges the
reconstructed line). Scoreboard, 482.pdf sheet 2, ROI 0.10,0.18,0.72,0.88:

| front-end                    | polylines | segments | covered | chamfer  | representation |
|------------------------------|-----------|----------|---------|----------|----------------|
| default trace (pre-merge)    | 119       | 412      | 38.4%   | 0.07 px  | centerlines    |
| blunt `--min-len 30`         | 924       | 2 001    | 74.5%   | 0.05 px  | + glyph debris |
| **merge-collinear (now default)** | **132** | 1 166   | **67.5%** | 0.07 px | ordered centerlines |
| vtracer 0.6 binary/polygon   | 11 095    | 147 415  | 93.7%   | 0.70 px  | OUTLINES (double contours, glyphs incl.) |

vtracer note (the banked experiment): shipped vtracer has no centerline mode;
binary/polygon traces ink OUTLINES — coverage looks superb but every stroke is
a double contour, useless for association without outline->centerline
post-processing. A fairer retry would feed it the linework-only mask. The
coverage metric alone is gameable — always read it next to polyline/segment
counts.

Next bottleneck (measured, not guessed): FACE CLOSURE. Even at 67.5% coverage,
planarize+extract_faces forms ~0 faces from the full-page world trace at any
snap/extend/tol — the skeleton still has gaps where labels sit on lines and
where the scan drops out. Work item: label-aware gap bridging (mask detected
text boxes, then close small gaps along collinear continuations) before
face extraction; then re-run the association study on the merged front-end.

## Iteration 16 — topology repair: first automated lot faces from the raster trace
`repair_topology` (plat2json.py, runs after merge_collinear, `--bridge-gaps`):
three join types measured off overlay_check's dangling-ends map — A) collinear
BRIDGE across label/dropout breaks, B) CORNER join through the direction-line
intersection (the shared vertex sits inside a dropped monument symbol),
C) T-EXTEND a free end onto crossing linework (with overshoot so planarize
splits). Dangling ends 162 -> 99; keep max_gap under the narrowest road width
(~180 px at 300 dpi) or radial lot lines bridge across the right-of-way.

Face probe corrections that cost a day of false "0 faces" (now baked into
face_check.py — use IT, not ad-hoc planarize calls):
  * do NOT extend segment endpoints (shatters chain fabric: 662 stubs);
  * do NOT snap_endpoints on polyline-derived plans (halves the edge count);
  * area cutoffs must come from the plan's scale — at the default plot-scale
    250 a 65,340 sqft lot is ~264 units^2, and a hardcoded ">=500" hid every
    real lot while the rings were closed all along.

Ladder (face_check.py --tol 0.25, lot band 100-600 units^2, ~19 lots printed):
  merge only               1 lot face
  + repair  60 px          4
  + repair 150 px          6   (+ a 565 = two lots sharing an unclosed divider)

Next blockers, in order of expected yield: (1) the OUTER BOUNDARY ring — label
runs + monument-symbol corners > 150 px still break west/north/east edges, so
every perimeter lot leaks into the outer face; fix is erasing text-like ink
before skeletonizing (reuse overlay_check's stroke-length/extent classifier on
the binary) rather than ever-larger bridges; (2) duplicate overlapping edges
from repair-merged chains (46 node-pairs) — dedupe in planarize consumption;
(3) auto-pick the lot band from the printed lot areas once the label reader
is wired in.

## Iteration 17 — area-validated lot faces: 8/18 parcels match printed areas
Targets from iter 16, all landed (this + prior commit):
1. **Corridor-gated long bridges + overlap welds** (repair_topology): beyond
   the road-width cap, a bridge needs strict collinearity AND an ink-free
   corridor (inline-label gaps are empty; a false road crossing always has
   curb ink). New overlap weld joins two traces of the same line that pass
   each other (ends point apart — planarize's parallel solve can never merge
   these). Lateral floor raised 4->6 px (DP eps + skeleton jitter + dash
   offset stack to ~5). Repair now logs its join counts to stderr.
2. **Duplicate-edge dedupe** in face_check (repair-merged chains overlap;
   same-node-pair straight edges are identical; dupes distort the face walk).
3. **Printed-areas oracle**: eval/goldens/area482.printed_areas.json (18
   parcels, self-checked vs printed acreage x 43560; LOT 5/11 cross-checked
   vs the COGO golden). face_check --printed-sqft RANSAC-fits the single
   sqft-per-unit^2 scale and validates faces: fitted 247.63 vs 248.0
   theoretical for 1"=100 ft traced at assumed 1:250.

**Scoreboard (482.pdf sheet 2, --bridge-gaps 0.5): 8/18 parcels closed AND
area-validated <= 0.3% (LOTs 1, 2, 4, 7, 9, 10, 12, 17)**; 11 faces total;
coverage 77.0%; on-ink 95.3% (the 4.7% is repair segments crossing blank
label gaps — by design). Session arc: 0 -> 4 -> 6 -> 8 validated lots.

Still open: LOTs 3, 5, 6, 8, 11, 13-16, TRACT A. Known blockers: the
563-unit face = two lots sharing an unclosed divider; cul-de-sac lots (5, 6,
11, TRACT A) need the curb arcs' junctions with radials to close; the outer
boundary ring west/north corners at monument symbols (long bridges fired
only once — corner-adjacent geometry, not collinear; needs corner-aware
long joins or symbol-aware vertex reconstruction). LOT 8 is the big
7-acre remainder bounded mostly by the outer ring.

## Iteration 18 — 13/18 parcels + the road ROW closed; open set correctly identified
Stitching grew into three gated tiers (face_check.py): short stub-stub joins;
long joins to 5.5 units (SIGN-AGNOSTIC — post-planarize stub directions flip
in overlap/stagger configs, trust alignment magnitude + collinearity; lateral
0.7 admits tight bulb-curb arcs); extra-long joins to 15 units for boundary
inline-label voids, gated by near-perfect collinearity AND a crossing-edge
test (the graph-level corridor check — an un-gated long join fused two lines
straddling the road and cut the closed road face in half). Stub-edge welds to
2.0 units with a directional gate. Iterating stitch+replanarize converges
after one round (tested to 3).

**Closed and area-validated (<=0.5%): TRACT A, the road ROW (252k sqft), LOTs
2, 4, 5, 6, 10, 11, 12, 13, 15, 16, 17. Open: LOTs 1, 3, 7, 8, 9.**

Two lessons burned in:
* The greedy area-match LABELS are arbitrary within an equal-area class
  (eight 65,340 lots) — probe-point identification against the actual plat
  showed several "matched LOT n" labels pointing at other same-size lots.
  face_check now flags these matches; per-class COUNTS are the metric.
  True identity needs the label reader (lot numbers) — planned.
* The open lots all ring the outer boundary / lot-8 block. Capture there is
  GOOD (boundary + lot-9 lines fully traced — verified by polyline-over-ink
  renders), so the breaks are joinery at corner monuments and long label
  voids on BIG rings: each of these lots has a much longer ring than the
  interior lots, accumulating more break-chances. Next session: per-ring
  autopsy with the graph-zoom + containing-cycle probes (both in scratch
  tooling now), likely needing corner-aware joins at boundary monuments
  (the X/triangle symbols eat the vertex and the two boundary legs meet at
  an angle, so no collinear tier can span them).

## Iteration 19 — corner joins close LOT 8: 16/18 parcels; the last two forensically mapped
Graph-level CORNER JOINS in face_check.stitch_graph (two free stubs whose
outward rays intersect ahead of both within ~3.5 units, corridor-checked)
rebuilt the boundary-monument corners: **16/18 parcels closed and
area-validated (<=0.7%), including LOT 8's 7-acre ring at 0.7%.** Open: LOTs
1 and 3 (physically — the printed "LOT 1 matched" line is a near-equal-value
mislabel: 65,523 vs 65,340 are cross-compatible at 8% tol; the face map is
the identity authority).

New capture mechanism: plat2json dash_trains — reconstructs DASHED lines from
sub-line_px components (elongation >= 1.7; axis test only on strongly
elongated members — thick dashes have unstable PCA axes; RANSAC-trim against
parallel-line hopping; uniform-spacing gate vs text) with an easement SHADOW
filter (a train parallel to a traced line within ~70 px at >50% of its length
is an easement; verified visually: all 48 easement trains dropped, no false
keeps).

## Iteration 20 — county parcel fabric comparator: identity adjudicated, open set confirmed
Geolocated the plat from its banked text keys in ONE query (Wyoming statewide
parcels FeatureServer, `legal LIKE '%AREA THIRTY 3 EST%'` -> all 18 parcels,
Sweetwater Co.). New `fabric_compare.py` + oracle snapshot
`eval/goldens/area482.fabric.utm26912.json`: faces via face_check's exact
graph path, printed-area scale fit, then a RANSAC-consensus similarity fit
onto the fabric (naive anchoring on unique-printed-area matches FAILS at
RMS 76 m — near-equal-value mislabels poison it; triple-sampled RANSAC scored
over all area-compatible pairs lands **RMS 0.25 m over 16 lots**; recovered
rotation 1.24 deg == UTM grid convergence, a free physical sanity check).

The fabric is a coarse AREA oracle (assessor geometry re-shoelaces to
0.1–1% of printed; its `landgrosss` equals the printed areas 18/18 exactly —
plat-derived, so a transcription check only) but AUTHORITATIVE on POSITION,
the axis our internal oracles can't see. Consequences for iteration 19:
* **Identity solved without the label reader** (for fabric-covered plats):
  position corrected 7/16 area-class labels — the "LOT 1 matched" face is
  actually LOT 15, confirming iteration 19's mislabel suspicion. Fabric
  position is the interim identity authority; the label reader remains the
  path for plats with no fabric (new/BLM/GLO).
* **Open set independently confirmed:** the two fabric lots with no face are
  exactly LOTs 1 and 3 — the joinery diagnosis stands, from an evidence
  channel outside the plan.
* **New tool for the 1/3 frontage work:** inverse-transform the fabric's
  LOT 1/3 polygons into plan units as search corridors for the dead
  100-200 px frontage chains (fabric may GUIDE capture; closure +
  printed-area gates still do the validating — keep the oracle out of the
  validation loop it feeds).

## Iteration 22 — first BC run (Example-plan / EPP46435): 31/36 day one, fingerprint retrieval validated
The GEOM-2031 Example-plan (36 metric lots, Fort St. John, raster scan,
placeholder plan number EPP99999) went through the full pipeline:
* **Fingerprint retrieval worked.** EPP99999 → 0 fabric hits (placeholder
  confirmed — reported as a finding). Parent text key EPP19291 is real; a
  BBOX + PARCEL_CLASS='Subdivision' sweep (233 parcels) matched the printed-
  areas golden 36/36 within 1.5% for **EPP46435** only (next best 20/36) —
  the anonymized plat's real identity, and a per-lot oracle, from areas alone.
* **Gates on a raster scan:** 31/36 printed areas matched first pass (0.2–6%
  deltas — looser than 482's vector-derived scan). fabric_compare: 27
  consensus lots, RMS 0.68 m, rotation −0.05 deg == the plan's grid bearings
  (ISA 50, UTM 10) — the physical sanity check again. Identity face→PID
  adjudicated (BC fabric has no lot numbers; anchor pairing is label-first,
  unique-VALUE fallback — value-only anchoring cannot separate Wyoming's
  ~1%-grade area bands, which is why label stays primary).
* **Ablation finding:** corner-monument erasure (482's +2 lots) REGRESSED
  this plat 31→28 — its corners are small iron posts shared with closed
  neighbours; discs merged faces (60→52). Now opt-in
  (--rescue-erase-corners). One plat-class's cure is another's poison;
  the corridor loop without erasure is neutral here (open set unchanged).
* Open set (by PID): 029-457-{653,661,971,637,963} — next: per-ring autopsy
  (obs #169 recipe: ring-vs-traced gap scan, bitmap check, LOOK).
Goldens banked: example_plan.printed_areas.json (36 lots, m2, self-checked
against printed dimensions), example_plan.fabric.utm26910.json (EPP46435
snapshot + identification provenance).

## Iteration 40 — LMP52538 single-parcel adjudication: drift confirmed, routing misrouted
PLR 7913-0014 p9 (Hub Engineering, June 2013, "2 Lot Layout" at 15095-68
Ave) — the 26-parcel case from iter 37's probe — turned out to be a
SINGLE-PARCEL ADJUDICATION case, not an extraction-queue case.
* **The sheet is a 2-lot proposal** (Lot 1: 1024 m², Lot 2: 756 m²),
  not a 26-lot subdivision. Claude vision autopsy confirmed: the two
  subject lots are a small pair at the right edge; the rest of the sheet
  is context (8 "FUT LOT" strips + adjacent-plan reference lots 13-18).
* **The fabric (LMP52538, 26 parcels 525-721 m²) reflects a LATER
  re-subdivision.** The 2013 proposal's 2 lots (1024/756 m²) no longer
  exist as registered parcels. This is the drift regime, confirmed.
* **Capture:** 17 faces, 6/26 areas matched (the 6 matches are context
  parcels that happen to align by area). Pose FAILED (0 consensus) —
  the proposal lotting has no geometric correspondence to the current
  fabric.
* **Routing bug found:** `plr_sweep` routed this as "extraction-queue"
  because the fabric has 26 parcels (≥2), but the actual proposal
  creates only 2 lots. The routing logic uses the FABRIC parcel count,
  not the SHEET's lot count. Fix: route by the VLM classifier's lot
  count or the text-layer lot count, not the fabric count. A 2-lot
  proposal with a 26-parcel fabric is single-parcel adjudication, not
  extraction.
* **Finding:** this is the fourth end-to-end case and the first to
  expose the routing bug. The drift regime (proposal → later
  re-subdivision) is common in Surrey's older PLR corpus — the 7913
  year (2013) is more drift-prone than 7914/7915 because the sites have
  had more time to be re-developed.
Banked: eval/goldens/lmp52538.summary.json. Fabric snapshot gitignored.
Next: fix the plr_sweep routing (use sheet lot count, not fabric count);
the 7913 classify is still running; EPP49074/EPP49261 (6 parcels each)
are the remaining extraction cases.

## Iteration 39 — EPP50321 extraction-regime end-to-end: 25/42 subdivision lots matched, Schedule A confirmed
PLR 7915-0005 p11 (McElhanney, Schedule A, EPP50321) — the 47-parcel
registered subdivision plan from iter 37's year-scale probe — went
through the full extraction chain.
* **Capture:** solid lot lines (no dash disease). First pass at scale
  1000: 24 faces, 17/47 areas matched. Tuned (scale 2000, min_len 150,
  bridge_gaps 0.4): 51 faces, **25/47 fabric areas matched** at 10% tol
  (25/42 subdivision lots — the 5 context parcels are Road/Park/large
  remainders not drawn as individual lots). Best matches at 0.0% area
  delta (029-674-662, 029-675-413, 029-675-359, 029-675-286).
* **Fabric pose:** shape anchor + rot-prior 90 + no-mirror: rot 92.32°,
  RMS 2.90 m, 2 consensus lots. Partial overlap (capture covers ~60%
  of fabric — the dense lot core, not the east-side context parcels)
  limits ICP consensus. Pose is roughly right (rot ~90, no mirror).
* **Claude vision autopsy:** capture covers the dense numbered-lot core
  (lots 1-45 along 31A/31B Ave); the east-side context parcels (A/EP
  35824, REM 22, 80/81) are unreconstructed — expected, as they're not
  subdivision lots. The 47-vs-25 gap is partly a denominator issue (5
  context parcels + capture gaps on the periphery).
* **Caveat (oracle hygiene):** the printed-areas golden is fabric-derived
  (NOT blind) — the text layer was too sparse for the grid-read protocol
  (only 10 VLM reads). A proper blind golden needs either a better text-
  layer position detector or a fabric-guided crop schedule (inverse-
  transform the fabric rings to page space). Banked as interim.
* **Finding:** this is the THIRD end-to-end case (after 482 and 0138 p15)
  and the FIRST sourced from the 7915 year. The extraction regime works
  (solid lines, registered plan, fabric oracle) but the capture-to-face
  yield (25/42) is lower than 482's 18/18 — the sheet is denser and the
  min_len/bridge_gaps tuning is more delicate. The corridor loop was
  inert (corridor within the existing crop).
Banked: eval/goldens/epp50321.printed_areas.fabric_derived.json (interim),
eval/goldens/epp50321.summary.json. Fabric snapshot gitignored.
Next: the 7913 classify is still running in the background; LMP52538
(26 parcels) is the next extraction case. The 0125 p16 dash-dot capture
(14/36) and the blind EPP50321 golden remain as standing work.

## Iteration 38 — dash-DOUBLE-dot (chain line) detection; 0125 p16 0→11/36 lots; curved-perimeter gap diagnosed
The 0125 p16 WSP Phase-I proposal drawing (iter 30's drift-regime unblock
target) uses **ISO chain lines** (dash-double-dot: long·short·short
repeating, period 3) for proposed lot boundaries — not the dash-dot
(period 2) the existing `--dash-patterns periodic` detector was built for.
Measured off the raster @200dpi (Kevin's direct pixel measurement): dash
~17px, dot ~4px, gap ~2px, period ~31px.
* **`_period_three_score` added** (plat2json.py): lag-3 repeatability +
  1:2 long:short count ratio per period. Wired into the periodic gate
  alongside the existing `_period_two_score` (dash-dot) and
  `_periodic_member_pattern` (bimodal). 25/25 tests pass, including new
  `test_chain_line_passes_lag_three_gate` (verifies dash-double-dot
  passes; dash-dot/uniform/irregular fail).
* **0125 p16 result: 0 → 11/36 lots matched** at 8% tol. dash_trains
  reconstructed 49 chain lines (was 0); face_check 20 → 29 faces (25
  ≥ 30 u²); printed-area gate 0 → 11/36. Corridor round → 12/36 (LOT
  2 1.0%, LOT 4 0.2%, LOT 7 0.0%, LOT 9 0.0%, LOT 33 0.0%, LOT 34 4.9%).
  Not yet the 25/36 acceptance threshold but the mechanism is proven.
* **Curved-perimeter gap diagnosed (the remaining 24 lots).** Claude
  vision autopsy (claude CLI, logged in for this session): the 12
  matched lots are interior lots bounded by SOLID party lines; the 24
  missing lots are bounded on one side by the chain-line PERIMETER
  (block outlines, ROW dedication, R=20/27/40 street returns). The
  chain dashes (~25px @ 300dpi) are below min_len (~202px), so only
  dash_trains-reconstructed lines survive — and dash_trains only keeps
  STRAIGHT trains (RANSAC straight-line fit). The curved perimeter
  chain lines are rejected. Fix: extend dash_trains to accept gently-
  curved trains (arc-fit instead of straight-line RANSAC), or lower
  min_len for chain-detected members.
* **Capture disease taxonomy updated:** the iter-30 "dash-dot capture"
  diagnosis was right that 0125 p16 has a dash disease, but the pattern
  is dash-DOUBLE-dot (chain), not dash-dot. And the real blocker is the
  CURVED perimeter, not the straight interior lines (which the new
  detector handles). This is a new capture-disease entry: "curved
  chain-line perimeter drops under straight-only dash_trains."
Next: extend dash_trains for curved trains (the 0125 p16 unblock); or
run EPP50321 (47 parcels, extraction regime) as the next end-to-end
case while the curve work waits.

## Iteration 37 — year-scale corpus probe: 7913/7915/7916 added, 5 new registered plans, BCP33476 scale-test flagged
Extended the Surrey PLR corpus beyond 7914-0100..0145 to three new years
and the 7914 tail.
* **Probe results:** 7914 extended 201→292 probed (194 fetched, collapsed
  at ~0376); 7913 probed 1-250 (188 fetched, still active); 7915 probed
  1-43 (27 fetched, collapsed at ~0043); 7916 probed 1-15 (12 fetched).
  Total corpus: 601 probed, 420 fetched (was 201/132).
* **New registered plans found (plannum + fabric-validated):**
  - **EPP50321** (47 parcels) — 7915-0005 p11. Best new extraction case.
  - **EPP49074** (6 parcels) — 7915-0028 p12.
  - **EPP49261** (6 parcels) — 7915-0033 p10.
  - **LMP52538** (26 parcels) — 7913-0014 p9.
  - BCP33476 (254 parcels) and EPP27233 (54 parcels) re-confirmed from
    7914 (already known from iter 28/35).
  Total: 6 fabric-validated registered plans (was 2).
* **Scale-test candidate:** BCP33476 (254 parcels) is flagged by the
  report, but iter 31 showed the PLR 7914-0142 p15 sheet is a certified
  rezoning survey (2 blocks), NOT a 254-lot phase plan — the 254 parcels
  come from the fabric query, not the sheet. The real scale-test prize
  (a PLR with a 100+ lot SCHEDULE sheet) remains unfound. EPP50321 (47
  parcels) is the best new extraction case.
* **Classify/orient still running** (background): 7913 classify at
  report 18 of ~188, 7914 classify picking up the 0146-0376 tail (11 new
  reports with site pages found). The 7913 classify will take hours
  (~188 reports × ~20 pages × ~5s/VLM call). Zero-hit reads routed to
  fingerprint retrieval (6 total); 1 single-parcel adjudication.
* **Finding:** the 79YY archive is URL-enumerable and the attrition is
  honest — 601 probed → 420 fetched → 54 with site-plan pages → 6
  fabric-validated registered plans. The yield rate (~1.4% of probed
  reports contain a registered-plan schedule) is low but non-zero;
  scaling to more years (7912, 7911, ...) is the route to more cases.
  The 100+ lot scale-test sheet may require a different source (county
  recorder final plats, not municipal PLRs).
Next: the 7913 classify will continue in the background; run plannum on
each batch as it completes. The 0125 p16 dash-dot capture disease
remains the real drift-regime unblock. EPP50321 (47 parcels) is the
next extraction case to run end-to-end.

## Iteration 36 — 0138 p15 end-to-end: fingerprint retrieval to NWP69179, drift-regime pose, capture disease corrected
PLR 7914-0138 p15 (CitiWest Consulting, MAR/14, project 14-3120) — the
~50-lot CitiWest PRELIMINARY LOT LAYOUT flagged in iteration 30 as a
drift-regime extraction candidate — went through the full chain.
* **Fingerprint retrieval identified the registered plan.** No plan number
  printed -> area-multiset route. Blind VLM read of 36 proposed lot+area
  pairs (text-layer position detection + single-answer crops + grid
  interpolation; 36/47 text-layer lot numbers read, 11 missing). PMBC bbox
  sweep at 156 St / 77 Ave (4473 parcels, 167 plans) scored by area multiset:
  **NWP69179 25/36 within 2% (28/36 within 5%), next best NWP77336 11/36**.
  NWP69179 is a 66-parcel registered subdivision at 326×192 m — the
  registration re-cut the 36-lot proposal, confirming the drift regime.
* **Capture disease corrected.** The iter-30 "dash-dot capture" diagnosis was
  wrong for THIS sheet: `--dash-patterns periodic` reconstructed 0 dash trains
  because the proposal uses SOLID lot lines, not dash-dot. (The dash-dot
  disease is real on 0125 p16, not here.) Capture at scale 800, ROI
  0.029-0.727 x 0.060-0.784, rot-aware text masking: 50 faces, **24/36
  printed areas matched at 8% tol**, scale fit 3.608 m²/u². Corridor round
  (44 open lots -> 26 open, 52 faces) improved coverage but the drift regime
  means many fabric lots genuinely have no proposal face.
* **Fabric pose is drift-regime weak.** Shape anchor + rot-prior 90 +
  no-mirror: 4 consensus lots, RMS 2.31 m, rot 95.02°. Best per-lot matches:
  LOT 12 cdist 0.14 m area -1.84%, LOT 13 cdist 1.33 m area +0.03%, LOT 19
  cdist 2.63 m area +2.66%. 26 fabric lots with no face — the proposal
  covers only part of the registered plan, and the registration re-lotted
  the site (the drift regime's defining feature, now confirmed at the
  per-lot level, not just the pose level as in iteration 25).
* **Honest status:** this is the SECOND drift-regime end-to-end case (after
  the Surrey pilot of iter 25), and the first sourced from the free PLR
  corpus. The fingerprint retrieval works (NWP69179 identified from 167
  candidates); the capture works (24/36 areas); the pose is the weak link
  because drift means the truth fits worse than an impostor by construction
  (iter 25's decisive negative result, now re-confirmed). Document-class
  priors (rot 90 from street grid, no-mirror from born-digital PDF) keep the
  pose on the right basin, but per-lot correspondence under drift needs the
  proposal-vs-registration lot mapping, not a similarity fit.
* Banked: `eval/goldens/plr_7914_0138_p15.printed_areas.json` (36 lots,
  blind), `corpus/surrey_plr/PLR_7914-0138-00.p15.fabric.NWP69179.json`
  (66 parcels), `eval/goldens/plr_7914_0138_p15.summary.json`.
Next: item 5 (year-scale probe — other 79YY years); the 0125 p16 dash-dot
capture disease remains the real drift-regime unblock (this sheet's "dash-dot"
diagnosis was a false attribution).

## Iteration 35 — gate/pose consumer contract, blind EPP60196 golden, dash-dot capture, and corpus expansion
* **BCP33476 identity is adjudicated, not merely closed.** Fixed-scale,
  no-mirror pose against ParcelMap BC passes at rotation 0.0 degrees,
  translation (518835.621, 5427979.179), trimmed boundary RMS 0.834 m,
  footprint coverage 0.984 / IoU 0.683, and seven held-out parcels agree
  on successor plan EPP49382. The posed artifact is
  `PLR_7914-0142-00.p15.gated.plan.json`.
* **The gate is now a producer/consumer contract.** `cogo_gate.py` emits
  stable ring IDs, provenance, common-frame raw traverses, post-PASS
  compass adjustment, and explicit PASS/FLAGGED/NOT_READ verdicts; it no
  longer silently falls back to greedy assignment above the combination
  cap. LS_IMPORTPLAN rejects missing/non-PASS `plat2json-gate-v1` artifacts
  before entity creation. Plugin tests: 54 package + 10 library passed.
* **EPP60196 blind golden completed:** Qwen2.5-VL-7B read 36/36 proposal
  lots from independently prompt-hashed central-parcel crops on duplicate
  pages 16/27. Fabric comparison is honestly multiset-only (ParcelMap has
  no lot labels): 34/35 registered subdivision areas are within 2%; the
  one exception is printed 291.0 vs fabric 298.7793 m2 (2.673%).
* **Opt-in dash-dot capture meets its tombstone gates.** `--dash-patterns
  periodic` adds round-dot/run-length and lag-2 alternating-gap models to
  the unchanged uniform detector, with additive deduplication and actual
  support-interval endpoints. On 0125 p16 at the frozen `--plot-scale
  1000`, closed faces improve 20 -> 25 (acceptance threshold). EPP27233
  remains 66 faces exactly; Area 482 remains 18/18 fabric/printed-area
  consensus at RMS 0.30 m; 0138 p15 remains 53 faces.
* **Corpus sweep hardened and expanded.** Stages are versioned,
  range-filtered, refreshable, and retry-safe; every candidate page gets
  an orientation prior; plan-number reads are immediately ParcelMap-
  validated and routed to extraction, fingerprint retrieval, or
  single-parcel adjudication. Probe grew from 46 to 201 application keys
  and 31 to 132 fetched PDFs through 7914-0300 (right-censored: sequence
  still active, no collapse). The first two classified tranches contain
  26 reports with lot-layout pages overall. New registered extraction
  case: 7914-0166 p9 / EPP31088, two fabric parcels and two captured faces.
  EPP50717's one fabric parcel is correctly quarantined as a likely
  reference read, not advertised as a subdivision extraction.

## Iteration 34 — Block B closes: SPLIT-COURSE association (not corner-aware collapse); both subject blocks survey-grade
* **Premise disproven before building (third time this session):** the
  iter-33 plan was "corner-aware bump collapse" to restore B's lost NW
  tuck. A zoom of the sheet showed there is NO tuck: "3.014" is printed
  vertically along B's WEST edge, collinear with 41.362 on the same
  straight line (3.014 + 41.362 = 44.376 ≈ east's 44.365). Surveyors
  SPLIT one straight course into two printed values at a point held for
  the adjacent parcel (A's jog corner lands on B's west line). The ring
  extractor's 4-course rectangle was CORRECT; the association model was
  incomplete.
* **cogo_gate split-course support:** distance candidates now include
  label PAIRS whose sum gates on the course length (once-per-ring
  consumption of both labels; combo cap raised to 1.5M — the pair axes
  tripled the space and the old 200k cap silently degraded A to greedy,
  a cap regression the closure ratio itself exposed).
* **Result: the sheet's full subject closes survey-grade from blind
  reads.** Block A 1.2 mm / 198.8 m (1:164,234), area -0.10%; Block B
  11.3 mm / 133.4 m (1:11,815), area -0.00% (990.2 m2 EXACT) — with
  the search choosing 3.014+41.362 for B's west side unprompted.
  Chain: free municipal PDF -> 7B blind reads on lewis -> subject_rings
  -> cogo_gate closure-min -> gates. Zero human dimension entry.
Next: fabric pose vs the 254-parcel snapshot (identity adjudication);
promote the gate into the LS_IMPORTPLAN path; 0125 blind golden;
year-scale probe.

## Iteration 33 — SURVEY-GRADE: Block A closes 1.2 mm (1:164,234) from blind reads; text-blob rejection + closure-min pairing
* **Mask fix (iter-32 last-mile (a)):** the jog was never fused by the
  close kernel alone — HEAVY TEXT BLOBS (bold labels erode to compact
  blobs, unlike linework which erodes to elongated traces) sat on the
  boundary and the close welded them into the band. subject_rings.py now
  rejects compact components between erode and dilate (keep iff
  bbox max >= 40 px OR elongation >= 2.2; dashes pass, glyphs drop).
  Result: Block A's ring recovered the 3.014 m jog AND its top-edge
  bumps vanished — 6 clean courses, ALL SIX associated from reads.
* **Pairing via closure minimization (iter-32 last-mile (b)):** the
  value gate alone picked nearest-azimuth for every EW course (all
  ~89.8°) and the wrong 22.291/22.341 sibling. The printed
  bearing+distance pairing is recoverable WITHOUT label positions:
  search the once-per-ring assignment permutations and MINIMIZE
  MISCLOSURE (bounded product space, cap 200k). Ladder measured on
  Block A: nearest-azimuth greedy 128 mm (1:1,557) -> correct sibling
  79 mm (1:2,506) -> closure-min pairing **1.2 mm (1:164,234)**,
  area -0.10%. The recovered assignment IS the sheet's printed pairing
  (89°45'58"+20.634, 89°45'13"+43.050, 359°51'09" west,
  359°55'54" east, 22.341 south-east). Survey-grade, better than the
  482 exemplar (1:154,989) — from BLIND VLM reads, automatic
  association, zero human dimension entry.
* **Block B correctly FLAGGED (1:102, area -2.96%):** its ring template
  is a plain 43.82x21.91 rectangle — the extractor lost B's NW tuck
  (west should be 41.362, east 44.365; 41.362+3.014=44.376 ✓ the same
  jog). Suspect: bump collapse at the corner where the persistence
  rule's "run after the step" is truncated by the ring corner. The
  gates quarantine B exactly as designed. Next: corner-aware collapse
  (don't collapse a step whose flank abuts a ring corner), then B
  should close all-read too.
Next: B's corner-aware ring fix; fabric pose vs the 254-parcel snapshot
(identity); promote the closure-min gate into the LS_IMPORTPLAN path;
0125 blind golden; year-scale probe.

## Iteration 32 — dimension-read leg MVP: heavy-outline rings + value-gated association + cogo gates run end-to-end on BCP33476 p15
* **New mechanism chain (scratchpad heavy_rings.py + assoc_cogo.py,
  session c93a33e1):** (1) SUBJECT-RING EXTRACTOR — the drawing
  convention "subject parcel = heavy (dashed) border" is machine-usable:
  erode(2)/dilate(3) stroke-width filter isolates the heavy band,
  close(15) bridges dashes, inner contours -> rings; (2) MANHATTAN
  REGULARIZATION (grid-aligned sheets: classify contour edges H/V, snap
  runs to medians) + half-band outward offset (per-edge normal via
  interior test — centroid heuristics misfire at notches); (3) BUMP
  COLLAPSE with the PERSISTENCE discriminator: a text-blob bump is
  short-along-edge and RETURNS to the prior level, a genuine jog's new
  level PERSISTS — depth thresholds cannot separate them (bumps 2.4-3.6m
  vs jog 3.014m), persistence does; (4) VALUE-GATED association (skill
  rule: distance gates by length, azimuth mod 180 by direction,
  once-per-ring pools, no positions needed on a 15-label sheet);
  (5) the closure + printed-area gates.
* **Results (hybrid traverse, read values where associated, capture
  lengths elsewhere):** Block A 6 courses, closure 465 mm / 198 m
  (1:426), area -1.98% vs printed 0.236 ha; Block B 6 courses, closure
  793 mm (1:168), area -4.88% vs printed 990.2 m2; B's three labelled
  sides all associated correctly (44.365 / 22.291 / 41.362).
  Raster-grade, NOT yet survey-grade — the gates are doing their job.
* **Last-mile defects (both understood):** (a) the close(15) morphology
  still fuses Block A's 3.014 m jog with block-B-corner texts, so A's
  south side stays one 42.6 m course and cannot split into
  20.634 + 22.341; (b) A's fragmented top (a residual 2.8 m step)
  frees 43.050 which the south then steals — value-plausible
  mis-association the area gate cannot see. Fix path: preserve the jog
  at mask level (directional close, or erase text blobs before the
  close), then A traverses all-read -> expect mm closure; add the
  read-pairing constraint (a bearing+distance printed together attach
  to the same course).
* 359-truncation heal codified: promote 35°M'S" to 359°M'S" only when a
  359-prefixed raw exists on the sheet (sibling evidence, not blanket).
Next: harden + promote heavy_rings/assoc_cogo into the repo (the gate
belongs between capture and LS_IMPORTPLAN per the skill); jog-preserving
morphology; pairing constraint; then fabric pose for identity.

## Iteration 31 — BCP33476 premise corrected: a FOURTH document class (certified rezoning survey), raster capture starved, dimension-read route indicated
* **Premise correction:** PLR 7914-0142 has NO 254-lot sheet. p15 is a
  certified BCLS rezoning survey (Murray & Assoc, Aug 2014, 1:750,
  metric): lots 119+120 of BCP33476 consolidated into Blocks A
  (0.236 ha) + B (990.2 m2), with ~11 context lots (118, 121-130).
  The "254 parcels ✓" of iteration 28 was the plan-KEY validation
  (the whole phase plan in PMBC), not sheet coverage. The scale test
  moves to whichever PLR attaches a full phase plan. p14 is the
  Douglas NCP zoning map (native vector, 2909 paths — context only);
  p10 is a 7-lot vector concept sheet.
* **Document-class taxonomy grows:** proposal drawing / registered-plan
  schedule / PRE-registration blank-number form / **certified rezoning
  survey** (extraction-regime survey data on a small site: printed
  metric bearings+distances every course, only 2 printed areas).
* **Raster capture starved (documented, not tuned further):** light
  rescan + bearing labels ON the lines (OCR-masked → >60 px holes;
  bridge capped by the ~94 px lane width) + drawing split into
  disconnected components (heavy subject outline vs light context).
  Best attempt 116 segs / 4 faces ≥25 u2 — cannot anchor 254-parcel
  fabric. plat2json gained `--roi` (explicit crop override; the
  largest-CC auto-crop clipped to the heavy blocks — 21 segs).
* **Banked:** BCP33476 fabric snapshot, 254 Subdivision parcels,
  corpus/surrey_plr/PLR_7914-0142-00.p15.fabric.BCP33476.json.
  No 2360 m2 parcel in fabric → the consolidation is registered under
  a different plan; identity must rest on neighbours 118/121-130.
* **Route decision pending:** this class wants the DIMENSION-READ
  (COGO) route — VLM-read the printed courses (metric DMS + metres),
  cogo_assemble closure per block, identity via fabric pose fit.
  ~10 courses/block, closure is the gate; the imperial-tuned read
  prompts need a metric variant. Right-sized as its own work block.
* **Dimension-read route VALIDATED same-day (blind read banked):**
  prep_plan tiled p15 (12 tiles, 300 dpi, tile 1100/overlap 200);
  vlm_read on workstation-lewis (7B, max-side 896, stock local prompt)
  → 43 labels, **100% recall on the subject blocks' courses**: all 9
  distances and all 6 azimuths present. The 359°-azimuth leading-digit
  truncation (359→35) appeared twice, both times healed by
  overlapping-tile duplicates. Noise = lot numbers tagged as distances
  + street/SRW names as bearings (the known ignore-list hardening
  item). Sanity: east/west side delta 56.370-53.382 ≈ the printed
  3.014 jog. Raw banked at
  eval/harness/_sources/bcp33476_rezoning/_vlm_reads.json.
  REMAINING BUILD for closure: label→segment ASSOCIATION on a raster
  sheet (vlm_read banks values, not positions) + metric cogo_assemble
  closure per block — the next work block.
Next: association + cogo closure for bcp33476_rezoning; 0125 blind
golden; 0138 p15 drift case (needs dash-dot capture); year-scale probe.

## Iteration 30 — rotated-page sweep; 0125 fingerprint-resolved to EPP60196 (no VLM needed, no capture needed)
* **Rotated-page census (post-fix):** 90 corpus pages carry /Rotate.
  Among manifest site_pages: 0109 p14 (fixed, iter 29); 0110 p16 is a
  classify false positive (architect context site plan); 0118 p19-21
  are architect duplex site plans (marginal); 0138 p15 is a ~50-lot
  CitiWest PRELIMINARY LOT LAYOUT — strong new drift-regime extraction
  candidate (orient prior already HIGH, rot 90); 0142 p10 is a 7-lot
  concept sketch with TRUE line-hatching (the hatch disease exists in
  the corpus after all — just not on EPP27233). BCP33476 is on 0142 p15,
  rot 0 — untouched by the mask bug.
* **0125 identity: EPP60196.** Iteration 28's "one misread to resolve"
  was doubly wrong: p16/p27 are the SAME WSP Phase-I proposal drawing
  (filed as Appendix II and Schedule A), the VLM read the printed
  EPP36953 CORRECTLY — it is an SRW reference absent from PMBC (0 hits
  even among Interest rows; likely assigned-but-never-registered) — and
  the registered plan number is printed nowhere on the sheet. Resolution
  came from iteration 22's fingerprint rung, capture-free: PMBC bbox
  sweep at 164 St/25 Ave (3865 parcels, 241 interests) → group by
  PLAN_NUMBER → area-multiset match against 30 sheet areas (human-read,
  provisional): EPP60196 28/30 within 2% over 39 parcels; next specific
  candidate 14/30 (BCP49118's 26/30 is base-rate noise from 121
  parcels). Corroboration: lots 2/3 EXACT (1240.0/1322.3 m2),
  PARCEL_START_DATE 2016-07-14 vs June-2015 proposal, extent 295x198 m,
  39-vs-36 parcels = registration drift (the 5586.7 m2 phase-II
  remainder re-cut). Snapshot + identification provenance banked at
  corpus/surrey_plr/PLR_7914-0125-00.p16.fabric.EPP60196.json;
  manifest resolved_plan set. NOT yet done: the blind VLM printed-areas
  golden (sheet multiset was human-read for retrieval only — do not
  reuse it as the golden; golden-blindness discipline).
* **New capture-disease entry (real this time): dash-dot proposed-lot
  linework.** 0125 p16 stalls are drawn dash-dot (proposal convention);
  plat2json closes 20 faces (perimeter/roads), raster_lots gets 16
  segments in the block ROI — dashes die at the component filter and
  dash_trains only partially rebuilds. Affects proposal drawings
  (drift regime) broadly, e.g. 0138 p15. Distinct from (and unlike)
  the phantom hatch disease.
Next: blind VLM golden for 0125/EPP60196 (grid single-answer reads —
faces unavailable until dash-dot capture lands); BCP33476 end-to-end;
0138 p15 as a drift-regime case; dash-dot capture mechanism; year-scale
probe.

## Iteration 29 — "hatch-erasure" dissolved: the north row was killed by /Rotate text-mask displacement, not shading; fix closes 8 more lots (25→33)
* **Diagnosis (stage autopsy before mechanism-building):** pixel probes
  showed the north row's gray fill is a rescan halftone that mostly
  binarizes to BACKGROUND — the shading was innocent. A stage-by-stage
  band autopsy (otsu → mask-text → comp-filter ink counts) found
  mask-text erasing 97 boxes at WRONG positions: page 14 carries
  /Rotate 90, and get_text("words") reports UNROTATED coords while
  get_pixmap renders the rotated view. Misplaced masks cut the row's
  side lines into sub-min_len fragments — the "shredded" look.
  Iteration 28's hatch theory was a false attribution; no hatch-erasure
  mechanism exists or is needed.
* **Fix (plat2json.py mask-text):** transform each word rect by
  page.rotation_matrix before painting. Identity at rot 0, so the 592
  unrotated corpus pages are provably byte-identical; 88+2 corpus pages
  are rotated and were ALL silently mis-masked until now. NOTE:
  assoc_study.py:294 had already documented this exact gotcha
  (county_test) — a coordinate-space lesson learned in one module must
  be swept across sibling call-sites immediately.
* **Result (iter-21/28 protocol, exactly one corridor round):** raw
  capture 20 consensus lots (was 17); corridor round-1 **33 consensus
  lots** (banked was 25), **19/19 printed areas matched**, RMS 1.35 m,
  rot 0.11° ≡ grid, scale 1.565 m/unit (matches banked 1.564). Open set
  29 → **7 + Road**: 029-172-{381,187,322,349,250,331}, 029-171-989.
  The north row is closed; this round-1 supersedes iteration 28's
  banked 25-lot capture.
* **Scoring gotcha re-learned:** fabric_compare's closing tolerances are
  absolute in plan units — scoring a --plot-scale 250 capture against
  the 1000-unit banked protocol collapsed faces 79→7 and mis-anchored
  (2.3x scale, −5.5° rot). When a new capture scores worse, control-run
  the BANKED artifact through today's harness before debugging the
  capture.
Next: BCP33476 end-to-end (254 parcels, scale test); fingerprint-resolve
the 0125 plan; year-scale probe. New: per-ring autopsy of the 7 remaining
EPP27233 opens (obs #169 recipe); other rotated-page corpus captures are
worth re-probing now that masks land correctly.

## Iteration 28 — EPP27233 corridor round (19/19, RMS 0.50); corpus staged to 31 reports with fabric-validated plan keys
* **EPP27233 corridor round:** consensus 17→25 lots, RMS 0.50 m,
  rot −0.01° ≡ grid, mean pair-IoU 0.93; golden re-read 17→19 lots,
  **19/19 blind areas matched**. A second corridor round REGRESSED
  (25→20 — rescue re-admitted debris; iteration 21's lesson holds), so
  round-1 is the banked capture. The 15 remaining open parcels are the
  **hatch-filled north row** — shaded parcels shred skeleton tracing; a
  hatch-detection/erasure mechanism (dense regular parallel strokes) is
  a new capture-disease entry. (The earlier "clipped west column" theory
  was a unit-confusion error — the corridor autopsy showed every open
  parcel inside the traced extent.)
* **Corpus staged: 46 probed → 31 fetched → 14 with lot-layout pages**
  (tightened classifier). Retro-validation of old positives: 0105 p14
  ("rot 0, high confidence" through the whole old orient stage) is a
  WAREHOUSE site plan; 0103 p18 a sales centre — downstream success does
  not validate upstream classification; old positives need re-checking
  whenever a criterion changes.
* **Plan-number stage (new `plr_sweep plannum`):** registered-plan
  schedules detected by reading the printed plan number, then
  fabric-validated immediately: EPP27233 → 54 parcels ✓; BCP33476
  (7914-0142) → 254 parcels ✓ (large phase plan); EPP36953/EPP36053
  (two similar reads, 7914-0125) → both 0 hits = one misread to resolve
  by fingerprint retrieval, not re-reading. Also found: an `EPP______`
  blank-number survey form (0117 p20) — a PRE-registration plan, a
  third document class between proposal drawing and registered plan.
Next: hatch-erasure mechanism; BCP33476 as the next extraction case
(254 parcels — a scale test); fingerprint-resolve the 0125 plan;
year-scale probe (7914 full range, then other years).

## Iteration 27 — EPP27233 end-to-end from a free PLR schedule: pipeline proven on corpus documents, capture gates coverage
The Schedule-A registered plan from PLR 7914-0109 (EPP27233, 54 fabric
parcels) went through the full chain — the first extraction case sourced
entirely from the free corpus.
* **Effective scale ≠ printed scale.** The sheet says 1:500; the letter-
  size PLR rescan reduced it ~1.57× (effective ~1:1575). The area-ratio
  RANSAC absorbed it automatically (fit 2.48 m²/u²) — plot-scale mistakes
  are self-correcting downstream, but never trust a title-block scale on
  a republished document.
* **Golden assembly recipe matured.** Tile-list reads hallucinated series
  (lots 20-40 all "252.0"); switched to per-face SINGLE-ANSWER crops from
  the traced faces (association by construction) with everything outside
  the face polygon MASKED white (29/54 parcels print "252.0" — margin
  bleed swamped the signal). Residuals: address numbers as lot numbers,
  lot-number echoed as area (band filter catches), duplicate lot numbers
  from the neighbouring plan on the same sheet (conflicts recorded).
  Blind, raw responses banked (eval/goldens/epp27233.vlm_raw.json).
* **First-pass scoreboard: 17/17 blind-golden areas matched** (worst
  5.8%); fabric identity 17 consensus lots, **RMS 0.44 m, rot 0.03° ≡
  grid**, mean pair-IoU 0.85 (extraction signature). Open set 20/54 —
  capture merges/fragments (79 faces vs 54 parcels) plus the largest-CC
  crop clipping the west column. Reading quality cannot exceed face
  quality: the corridor-loop capture round comes before a golden re-read.
* Banked: epp27233.printed_areas.partial.json (17 lots, cross-validated),
  epp27233.fabric.utm26910.json. Classifier criterion tightened
  (numbered lots as parcels; covers/sign-plans excluded).
Next: corridor loop on the 20 open parcels (crop extension for the west
column), golden re-read to ~53 lots, then batch the recipe across the
other Schedule-A reports in the corpus.

## Iteration 26 — VLM orientation prior automated; first Surrey PLR corpus batch (and a licensing jackpot)
The manual priors from iteration 25 are now derived from the document
itself, and the corpus machinery exists end-to-end.
* **orient_prior.py** (blind Qwen2.5-VL read → rule engine → --rot-prior/
  --no-mirror): single-answer questions per edge strip ("one street name
  or NONE" — list-style prompts hallucinated arithmetic series: '71, 69,
  67 … 53 AVENUE'); label direction from WHICH PASS reads it (unrotated =
  horizontal, 90-rotated = vertical; the model's own direction attribute
  normalises rotated text, and vertical labels return null unrotated per
  obs #175); majority family vote so a residual ghost cannot poison
  {0,180} vs {90,270}; sense from numbered pairs (Surrey avenues increase
  north, streets east) + north arrow; conservative confidence downgrades.
  Pilot validation: rot=0/no-mirror/medium from the real labels, and the
  derived prior reproduces the manual-prior adjudication exactly.
* **plr_sweep.py**: the archive is URL-enumerable
  (surrey.ca/sites/default/files/planning-reports/PLR_79YY-NNNN-00.pdf).
  First batch: 16 probed → 10 fetched → 9 with a site-plan page (VLM
  thumbnail classifier) → 4 orientation priors first-pass. Classifier
  recall good (the pilot's true sheet found); two precision issues
  logged: report covers classify YES (location sketches — take the LAST
  non-cover hit; drawing sheets cluster in appendices) and building/sign
  site plans classify YES (tighten to "numbered lots as parcels").
* **The jackpot (7914-0109 p14):** some PLRs attach the REGISTERED
  subdivision plan as Schedule A — a full EPP27233 sheet with the plan
  number printed, ~53 lots with printed m² areas, complete street labels.
  Free plan images in the extraction regime: the corpus is DUAL
  (drift-regime proposals + extraction-regime registered plans), which
  directly softens the paper's LTSA plan-image licensing limitation
  (§10). Registered-plan schedules can seed extraction-regime goldens at
  corpus scale without a research agreement.
Next: tighten the classifier criterion; small-label recall on dense
registered sheets (0109 returned inconclusive at strip resolution);
then per-report golden assembly for the drift stage, starting with the
Schedule-A registered plans where the printed areas double as goldens
AND retrieval fingerprints (iteration 22's rung).

## Iteration 25 — drift-regime pose adjudication solved by document-class priors; per-lot drift table delivered
The Surrey pilot's mirror tie is broken and the drift deliverable works
end-to-end: `fabric_fetch --context-buffer` (new PMBC bbox provider) +
`fabric_compare --rot-prior --no-mirror` adjudicate the proposal onto
EPP75792 at rot −0.42 deg unmirrored and emit a position-verified per-lot
drift table (LOT 11 −0.4%, LOT 1 −5.8%, corner lots −18/−25%, LOT 18/19
+15% — obs #175's relayout signature, now by position, not value-matching).
* **The decisive negative result first:** exhaustive elimination showed
  every pure-geometry arbiter saturates under the symmetry group of an
  orthogonal suburban grid — lot-centroid consensus, reverse coverage,
  transversal crossings, per-lot ring IoU, block-outline IoU (measured:
  0.531 true vs 0.492 mirrored). The killer measurement: the POLISHED TRUE
  pose scores sum-IoU 4.97/8 pairs; a mirrored ~0-deg impostor scores
  5.82/9. Under relayout drift the truth fits WORSE by construction —
  the drift regime's disagreement-is-signal operating at pose level.
  Fit CANNOT choose the pose; document-class priors can: --rot-prior
  (street-grid alignment; cardinal in Surrey; VLM-readable north arrow /
  street names elsewhere) and --no-mirror (born-digital PDFs are plan
  views). Both automatable corpus-wide.
* **New plumbing, each piece bought by a measured failure:**
  fabric_fetch --context-buffer fetches every parcel in the drawing's
  buffered extent flagged context:true (obs #181: fetch the oracle for
  what the document DRAWS); context extends only the ICP target and road
  detection — anchors/consensus/coverage/assignment stay subject-only.
  Separate caps + coarser context sampling (520 shared-cap context parcels
  starved the subject to ~500 pts); road-locked variant subject-only
  (context parks/schools exploded the pool to 3243 candidates);
  correlation-scored seeding — every (mirror, scale, rotation) scored by
  raster cross-correlation peak, which supplies the translation for free
  and is immune to the title-block centroid skew and forward-trim scale
  collapse that starved the true basin; RAW correlation poses join the
  candidate pool un-refined (in cluttered partial overlap the ICP
  objective walks correct seeds away; consensus-umeyama polish refines
  from structural pairings instead); arbitration = SUM of per-pair ring
  IoU (shape, not position — a 90-deg-rotated elongated lot overlaps its
  parcel ~0.3 where an aligned-but-drifted one scores ~0.8).
* **Extraction-regime regressions all pass, slightly improved:** 482
  shape: 18 pairs, sum-IoU 17.85, RMS 0.28 m, rot 1.23; EPP46435 auto:
  27 pairs, sum-IoU 26.68, RMS 0.69 m, rot −0.04; 482 label-anchor path
  byte-identical behavior.
* **Free drift meter:** mean per-pair ring IoU ≈ 0.99 in the extraction
  regime vs ≈ 0.72 under relayout drift — distinguishes the regimes
  automatically and quantifies drift magnitude per plan.
Caveats: pilot pose residual ~1-4 m centroid distances and scale ~8%
under the per-lot-area estimate — adequate for per-lot correspondence,
not for mm-grade claims; drift percentages carry that pose noise.
Next: VLM orientation prior (north arrow + street names -> --rot-prior/
--no-mirror inputs) to remove the manual prior; then the Surrey PLR
corpus sweep.

## Iteration 24 — shape-based anchoring (boundary ICP): the drift-regime anchor + the anchor-starvation fallback, in one mechanism
fabric_compare gains `--anchor {auto,shape}`: trimmed similarity ICP between
edge-sampled face rings (plan units) and fabric parcel rings (metres), no
area-value correspondence anywhere in the fit. Auto mode falls back to shape
when value anchoring starves OR when the anchor RANSAC consensus degenerates
(<4) — closing iteration 23's validator collapse.
* **Design, each piece bought by a measured failure:** area-fit-seeded scale
  brackets (x0.88/1.0/1.14); coarse 5-deg rotation sweep with SYMMETRIC
  scoring (forward trimmed NN alone rewards scale collapse — every pilot
  seed came from the smallest bracket and rode to the clamp; the reverse
  term prices uncovered fabric); clamp-saturated candidates quarantined;
  **phase-correlation translation seeding** per rotation seed (EPP46435's
  equal-area double-row grid locked a 17-lot false consensus ONE LOT
  SPACING over (~17 m); correlation of the rasterized clouds sees the
  block ends the ICP trim discards, and every lattice peak becomes a
  candidate); arbitration = (re-estimated consensus, then reverse
  fabric-coverage RMS), consensus-polish accepted only if coverage does
  not degrade — the two metrics are blind in different regimes (coverage
  picked a mirrored impostor on the cluttered pilot; consensus alone
  saturates under loose tolerances). Plus a nan guard in umeyama
  (degenerate 1-anchor fits now raise instead of emitting RMS=nan).
* **Extraction-regime validation — both banked fits reproduced exactly
  from geometry alone:** 482: 18 consensus, RMS 0.30 m, rot 1.23 deg
  (banked: 18 / 0.30 / 1.24); EPP46435 post-weld-fix (where value
  anchoring collapsed to 1 consensus): 27 consensus, RMS 0.69 m,
  rot −0.04 deg, scale 0.99850 (banked: 27 / 0.68 / −0.05 / 0.99828).
  The corridor loop on EPP46435 is unblocked.
* **The banked Surrey pilot transform was WRONG** (rot −35.69, scale 3.740,
  n_consensus=2 — its consensus was its own two seeds, so the gate passed
  trivially): independent trimmed point-RMS against the fabric = 212 m. The
  true pose is rot ≈ 0 (Surrey's street grid is cardinal and the drawing is
  axis-aligned; the tilted north arrow is decorative), scale ≈ 3.29 (per-lot
  area ratios). Rule now on the record: a fit whose consensus equals its
  seed count is unvalidated; obs #175's drift areas survive, its positions
  do not.
* **Drift-regime honest status:** even hand-built, the true pilot pose
  scores ncons 8 / coverage 2.27 m — statistically tied with a mirrored
  ~180-deg impostor (8 / 2.14). Not an algorithm gap but a DATA-SCOPE gap:
  the drawing covers a neighbourhood; the snapshot covers only the subject
  plan's 22 parcels, so every tie-breaking asymmetry (internal road — not
  an enclosed face, it connects to the street grid; adjacent street frame;
  neighbour frontages) has no counterpart in the target. Next tool:
  `fabric_fetch --bbox` (snapshot the drawn extent, score coverage on the
  subject parcels only, corroborate with neighbour frontage edges), with
  VLM-read street names / north arrow as the text-side orientation prior.
Per-lot drift correspondence then falls out of the final 1:1 position
assignment — the remaining new algorithm between here and a Surrey-wide
planning-report corpus run.

## Iteration 23 — BC open-set autopsy: a FOURTH disease (captured but unwelded); degenerate self-weld fixed, 31→32/36
Per-ring autopsy of the 5 open PIDs (obs #169 recipe) with a twist ending:
* **Gap scan came back EMPTY.** All five rings fully covered — every sample
  within 0.8 u of raw traced ink and 1.2 u of post-stitch graph edges. Not
  "chains died", not "never captured": a fourth disease, **captured but
  topologically unwelded**. (A first scan variant that filtered graph edges
  by ENDPOINT distance to the ring-segment axis reported a false 11.6-u gap
  on LOT 34's frontage and nearly launched a wrong min-len fix — point-sample
  against whole segments.)
* **Face-encloses-centroid on the scorer's own graph found the disease in
  one query:** two merged blobs — LOTs 1+2+3+4 as one 2815 u^2 face
  (printed sum 2836, −0.7%) and 34+35+a road-band sliver over lots 28–33 as
  1866 u^2. Rendering the blob polygons filled on the raster showed the leak
  paths immediately (red loops wrapping the west-corner monument circles).
* **Root cause (micro-zoom + graph interrogation at one corner):** each
  shared lot line ends in a ~0.4-u stub at an open-circle monument.
  stitch_graph's stub-edge weld took only the single NEAREST non-incident
  edge; pt_seg clamps the projection to the edge endpoint, and for these
  stubs that endpoint is the stub's own chain neighbour — the weld appended
  a **parallel duplicate edge** (topological no-op), counted it as success,
  and the real target (the boundary chain through the circle, 1.1 u away,
  inside weld_r=2.0) was never tried.
* **Fix (face_check.py):** weld candidates collected within weld_r and tried
  nearest-first, skipping degenerate results (clamped endpoint already
  adjacent to the stub). Gates: **EPP46435 31→32/36** — LOT 2 face 720.7
  (printed 720.0), LOT 3 face 717.9 (printed 717.4); **482 unchanged 18/18**
  (scale fit identical). All five former opens now resolve to distinct
  faces; remaining misses are new, smaller diseases: LOT 4 trimmed by its
  BCP32493 R/W strip (534.8 vs 562.9), LOT 1 in a reduced 2694 blob, 34/35
  split irregularly across the fat road band.
* **Validator fragility found (open):** the improved face set shifted the
  area-scale fit 1.01→1.02, which shifted the unique-value ANCHOR candidates
  onto exactly the still-broken lots (LOT 1/6/7); the drift-regime <2-anchor
  abort then killed the similarity fit (27 consensus → 1, RMS nan — an
  unguarded var=0 division). fabric_compare needs (a) fallback to the broad
  area-compatible-pairs RANSAC when unique-value anchoring starves in
  extraction-validation regime, (b) a nan guard. Until then the corridor
  loop is blocked on this plat. Lesson: validate every capture change
  through the WHOLE oracle chain — the gate nearest the change passing
  while a downstream oracle collapses is a real mode.
Next: fabric_compare anchor fallback; then LOT 4's interest-strip split,
LOT 1's remaining blob, and the 34/35 fat-band frontage.

## Iteration 21 — corridor-guided capture closes 18/18
The fabric corridor (fabric_compare --corridor-out, iteration 20) now drives
three capture mechanisms in plat2json, ALL inert without --rescue-corridor:
1. **Corridor crop extension.** The real LOT 1 blocker was never min_len:
   the largest-CC crop CLIPPED its entire east frontage (solid 265.54' line
   + corner monument were separate CCs beyond the bbox+4% margin — the
   traced drive line ended 3 px from the crop edge). Corridor bbox extends
   the crop; the title block can never be pulled in. This alone closed
   LOT 1 (17/18).
2. **Corridor-gated sub-min_len rescue** (--rescue-floor, default 0.4x).
   Transitional here: the final 18/18 run rescues 0 chains — and one
   intermediate run showed rescue re-admitting a monument-symbol OUTLINE,
   which glued LOT 3's corner into a stub-less squiggle blob no stitch tier
   could use. Lesson: at symbol corners, REMOVAL beats addition.
3. **Corner-monument disc erasure.** LOT 3's north corner is a triangle+dot
   monument the boundary lines end AT; its traced outline dead-loops the
   graph. Discs (corridor halfwidth + 22 px) erased at fabric-ring corner
   vertices (>20 deg direction change) leave clean stubs that repair
   bridges + face_check corner joins rebuild. This closed LOT 3.

**Scoreboard: 18/18 parcels closed and printed-area matched.** 17 lots
within 0.9% (LOT 1 0.0%, LOT 3 0.0%); the LOT-7-position face is the
outlier at 1.24% and LOT 6 drifted to 0.76% (corner erasure bruises
adjacent geometry mildly — acceptable, flagged). fabric_compare: 18
consensus lots, RMS 0.30 m, no face-less fabric lots. Oracle hygiene:
the corridor GUIDED capture; area validation is against the printed
golden the capture never saw, so LOT 3 at +0.00% is independent.

Reproduce:
    python fabric_compare.py PLAN.json eval/goldens/area482.fabric.utm26912.json \
        eval/goldens/area482.printed_areas.json --corridor-out COR.json \
        --corridor-lots "LOT 1,LOT 3" --corridor-halfwidth-m 3.0
    python plat2json.py 482.pdf PLAN18.json --page 1 --bridge-gaps 0.5 \
        --rescue-corridor COR.json --rescue-floor 0.35

LOTs 1/3 forensics (superseded by iteration 21; kept for the record — note
the min_len hypothesis was WRONG for LOT 1, it was the crop): their shared
Yellowstone frontage's
LOWER half is traced (poly ~12); the UPPER half is solid ink, in the skeleton,
but its 100-200 px junction-chopped chains die at the min_len cut — at
--min-len 100 LOT 3 closes (0.7%) but debris re-admission splits the road
face and degrades everything (LOT 11 3.0%, LOT 8 1.2%): the global knob is
the wrong tool. An "extension rescue" of sub-min_len chains collinear off
accepted ends was tried and REVERTED (-1 parcel: a rescued chain cut LOT 8's
ring without closing 1/3). Next candidates: understand why repair's phase A
does not merge those 100-200 px frontage chains (end hooks from label
touching are suspected — check end_dir quality there), or a dash_trains
variant seeded from the frontage's 95 px dash components (they pass the CC
filter, so they are skeleton chains, not dash_train candidates — the two
mechanisms currently have a coverage seam at [line_px, min_len]).
