#!/usr/bin/env python3
"""golden_fabric_check.py — verify printed-areas goldens against the
LTSA parcel fabric.

For every golden with a fabric snapshot (corpus/surrey_plr/
PLR_<app>.p*.fabric.<PLAN>.json, fetched via fabric_fetch.py), compare the
golden's printed areas against the fabric's geometry-derived parcel areas.
Fabric parcels carry PIDs, not lot numbers, so matching is by area
multiset: sort both sides, greedily pair each golden area with the nearest
unused fabric area, and score the agreement.

A registered plan's printed and fabric areas agree to ~1-2%, so wholesale
disagreement means the golden's values are fabricated (e.g. the 264.8-m2
smear on 7914-0109-00) even when the lot count is right.

Verdicts: pass (>=80% of lots matched within tolerance), warn (50-80%),
fail (<50%). Results -> eval/goldens/_fabric_check.json (read by the
labeller).

    python eval/golden_fabric_check.py [--tol-pct 2.5] [--tol-abs 3.0]
"""
import argparse
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus" / "surrey_plr"
GOLDENS = ROOT / "eval" / "goldens"
OUT = GOLDENS / "_fabric_check.json"


def snapshots_for(app):
    pats = glob.glob(str(CORPUS / f"PLR_{app}.p*.fabric.*.json"))
    return [p for p in pats if "context" not in Path(p).name]


def compare(golden_areas, fabric_areas, tol_pct, tol_abs):
    """Greedy nearest pairing of two area multisets."""
    fab = sorted(fabric_areas)
    pairs = []
    used = [False] * len(fab)
    for a in sorted(golden_areas):
        best, best_d = None, None
        for i, f in enumerate(fab):
            if used[i]:
                continue
            d = abs(a - f)
            if best_d is None or d < best_d:
                best, best_d = i, d
        if best is None:
            pairs.append((a, None, None))
            continue
        used[best] = True
        pairs.append((a, fab[best], best_d))
    matched = sum(1 for a, f, d in pairs
                  if f is not None and d <= max(tol_abs, a * tol_pct / 100))
    rel = sorted(d / a for a, f, d in pairs if f and a)
    return {
        "n_golden": len(golden_areas),
        "n_fabric": len(fabric_areas),
        "matched": matched,
        "match_pct": round(100 * matched / max(1, len(golden_areas)), 1),
        "median_rel_err_pct": round(100 * rel[len(rel) // 2], 2) if rel else None,
        "pairs_sample": [(a, f, round(d, 1) if d is not None else None)
                         for a, f, d in pairs[:60]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol-pct", type=float, default=2.5)
    ap.add_argument("--tol-abs", type=float, default=3.0)
    a = ap.parse_args()

    results = {}
    for gp in sorted(glob.glob(str(GOLDENS / "plr_79*.printed_areas.json"))):
        app = re.search(r"plr_(.+)\.printed_areas", gp).group(1)
        snaps = snapshots_for(app)
        if not snaps:
            continue
        golden = json.loads(Path(gp).read_text())
        g_areas = [p["area"] for p in golden["parcels"]]
        best = None
        for sp in snaps:
            snap = json.loads(Path(sp).read_text())
            f_areas = [p["area"] for p in snap.get("parcels", [])]
            if not f_areas:
                continue
            r = compare(g_areas, f_areas, a.tol_pct, a.tol_abs)
            r["snapshot"] = Path(sp).name
            plan = re.search(r"fabric\.([A-Z0-9]+)\.json", sp)
            r["plan"] = plan.group(1) if plan else "?"
            if best is None or r["match_pct"] > best["match_pct"]:
                best = r
        if best is None:
            continue
        best["verdict"] = ("pass" if best["match_pct"] >= 80 else
                           "warn" if best["match_pct"] >= 50 else "fail")
        results[app] = best
        print(f"{app}: {best['verdict']:4}  {best['matched']}/"
              f"{best['n_golden']} lots within tol vs {best['plan']} "
              f"({best['n_fabric']} fabric parcels, median err "
              f"{best['median_rel_err_pct']}%)")

    OUT.write_text(json.dumps(results, indent=1, sort_keys=True))
    print(f"\n{len(results)} goldens checked -> {OUT}")


if __name__ == "__main__":
    main()
