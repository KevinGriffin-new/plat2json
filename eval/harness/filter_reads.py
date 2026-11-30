#!/usr/bin/env python3
"""Post-hoc filter for VLM course reads.

Drops labels that fail a format check, and (when plat2json geometry exists)
labels that do not agree with any recovered segment: bearings within 3'
(mod 180) of a segment azimuth, distances within 0.2 of a segment length
after the same median ratio-vote scale score_run uses.

This is not sheet-specific and does not look at goldens. Thresholds are
the ones score_run already publishes (3', 0.2). Write a filtered JSON
that score_run.py --reads can score, so we can see whether key recall
survives after junk fragments are dropped.

    python eval/harness/filter_reads.py <slug> --reads path.json --out path.filtered.json
"""
from __future__ import annotations

import argparse, json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "score"))

import geom_crops as GC  # noqa: E402
import score_run as SR  # noqa: E402


def load_items(path):
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    raise ValueError(f"unrecognised reads JSON: {path}")


def is_bearing(item):
    kind = (item.get("kind") or "").lower()
    raw = item.get("raw") or ""
    if kind == "bearing":
        return True
    if kind:
        return False
    return SR.dms(raw) is not None


def is_distance(item):
    kind = (item.get("kind") or "").lower()
    raw = item.get("raw") or ""
    if kind == "distance":
        return True
    if kind:
        return False
    return SR.num(raw) is not None


def format_ok(item):
    return isinstance(item, dict) and GC.validate_item(item)


def ratio_vote_scale(distances, seglens, k_max=8):
    vd = sorted((d for d in distances if d and d > 0), reverse=True)
    gd = sorted((s for s in seglens if s and s > 0), reverse=True)
    if not vd or not gd:
        return None
    K = min(k_max, len(vd), len(gd))
    ratios = [vd[k] / gd[k] for k in range(K) if gd[k]]
    if not ratios:
        return None
    return statistics.median(ratios)


def agrees_bearing(item, seg_az, tol=0.05):
    cands = SR.dms_cands(item.get("raw") or "")
    if not cands or not seg_az:
        return False
    for a in cands:
        for g in seg_az:
            d = min((a - g) % 180, 180 - ((a - g) % 180))
            if d <= tol:
                return True
    return False


def agrees_distance(item, scaled_lens, tol=0.2):
    v = SR.num(item.get("raw") or "")
    if v is None or not scaled_lens:
        return False
    return any(abs(v - g) <= tol for g in scaled_lens)



def filter_items(items, lines, mode="bearing-geom"):
    """Return (kept, stats).

    mode:
      fragments     — drop only labels score_run already counts as fragments
                      (bearing with no parseable DMS, or distance with no
                      parseable number). Key recall is unchanged by construction.
      format        — drop items that fail geom_crops.validate_item (stricter;
                      can drop true "Length: 12.34'" distances and keep fewer
                      coordinate-like strings)
      bearing-geom  — format, plus drop bearings that do not match any
                      segment azimuth within 3' (mod 180). Distances and
                      curve rows that passed format are kept. Scale-free.
      full-geom     — also drop distances that do not match a segment
                      length within 0.2 after score_run's ratio-vote scale.
                      This can destroy recall when the vote scale is wrong
                      (wrong plot-scale / mixed units); treat as experimental.
    """
    if mode not in {"fragments", "format", "bearing-geom", "full-geom"}:
        raise ValueError(mode)
    stats = {
        "input": len(items),
        "format_kept": 0,
        "format_dropped": 0,
        "geom_kept": 0,
        "geom_dropped": 0,
        "geom_skipped_no_lines": 0,
        "scale": None,
        "mode": mode,
    }
    if mode == "fragments":
        kept = []
        for it in items:
            if not isinstance(it, dict):
                stats["format_dropped"] += 1
                continue
            raw = it.get("raw") or ""
            frag = ((is_bearing(it) and SR.dms(raw) is None) or
                    (is_distance(it) and SR.num(raw) is None))
            if frag:
                stats["format_dropped"] += 1
            else:
                kept.append(it)
                stats["format_kept"] += 1
        stats["geom_kept"] = len(kept)
        return kept, stats

    formatted = []
    for it in items:
        if format_ok(it):
            formatted.append(it)
            stats["format_kept"] += 1
        else:
            stats["format_dropped"] += 1

    if mode == "format" or not lines:
        if mode != "format" and not lines:
            stats["geom_skipped_no_lines"] = len(formatted)
        stats["geom_kept"] = len(formatted)
        stats["geom_dropped"] = 0
        return formatted, stats

    seg_az = SR.segaz(lines)
    seg_len = SR.seglens(lines)
    vd = [SR.num(it.get("raw") or "") for it in formatted if is_distance(it)]
    vd = [v for v in vd if v is not None]
    scale = ratio_vote_scale(vd, seg_len)
    stats["scale"] = scale
    scaled = [s * scale for s in seg_len] if scale else []

    kept = []
    for it in formatted:
        if is_bearing(it):
            ok = agrees_bearing(it, seg_az)
        elif is_distance(it) and mode == "full-geom":
            ok = bool(scaled) and agrees_distance(it, scaled)
        else:
            ok = True
        if ok:
            kept.append(it)
            stats["geom_kept"] += 1
        else:
            stats["geom_dropped"] += 1
    return kept, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--reads", required=True)
    ap.add_argument("--plan", default=None,
                    help="override _plan_plat2json.json (default: _sources/<slug>/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default=None,
                    help="optional JSON path for drop counts")
    ap.add_argument("--mode", default="fragments",
                    choices=["fragments", "format", "bearing-geom", "full-geom"])
    a = ap.parse_args()
    base = os.path.join(HERE, "_sources", a.slug)
    plan_path = a.plan or os.path.join(base, "_plan_plat2json.json")
    items = load_items(a.reads)
    lines = []
    if os.path.exists(plan_path):
        plat = json.load(open(plan_path, encoding="utf-8"))
        lines = plat.get("lines") or []
    kept, stats = filter_items(items, lines, mode=a.mode)
    stats["slug"] = a.slug
    stats["reads"] = a.reads
    stats["plan"] = plan_path if os.path.exists(plan_path) else None
    stats["n_segments"] = len(lines)
    stats["output"] = a.out
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    json.dump(kept, open(a.out, "w", encoding="utf-8"), indent=2)
    if a.stats:
        json.dump(stats, open(a.stats, "w", encoding="utf-8"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
