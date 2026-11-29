#!/usr/bin/env python3
"""Exact-string compare of PaddleOCR vs VLM on the same chips, plus a simple
ensemble rule evaluated on a calibrate/hold-out split.

Seed is written down (default 20261129-ocr). Dev keys only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import assoc_assign as AA


def norm_id(x):
    return AA.normalize_lot_id(x) if x else None


def exact_pair(a, b):
    a, b = (a or "").strip(), (b or "").strip()
    if not a and not b:
        return "both_empty"
    if a == b and a:
        return "agree"
    if not a or not b:
        return "one_empty"
    return "disagree"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-lots", default=None, help="read_lot_crops JSON")
    ap.add_argument("--ocr-lots", default=None, help="chip_ocr JSON on the same chips")
    ap.add_argument("--golden", default=None)
    ap.add_argument("--seed", default="20261129-ocr")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    report = {"seed": a.seed, "pairs": [], "summary": {}}

    if a.vlm_lots and a.ocr_lots:
        vlm = json.load(open(a.vlm_lots, encoding="utf-8"))
        ocr = json.load(open(a.ocr_lots, encoding="utf-8"))
        # Map OCR results by face_###.png / face_###_label.png
        by_face = {}
        for rec in ocr.get("results") or ocr:
            name = os.path.basename(rec.get("path") or "")
            # face_007.png or face_007_label.png
            import re
            m = re.match(r"face_(\d+)", name)
            if not m:
                continue
            fi = int(m.group(1))
            # Prefer a label-chip OCR if present.
            prev = by_face.get(fi)
            if prev is None or ("_label" in name and "_label" not in os.path.basename(prev.get("path", ""))):
                by_face[fi] = rec
        gold_ids = set()
        if a.golden:
            g = json.load(open(a.golden, encoding="utf-8"))
            gold_ids = {AA.normalize_lot_id(p["id"]) for p in (g.get("parcels") or g.get("lots") or [])}

        for row in vlm.get("reads") or []:
            fi = row["face"]
            oc = by_face.get(fi) or {}
            v_id = norm_id(row.get("id"))
            o_id = norm_id(oc.get("lot"))
            verdict = exact_pair(v_id, o_id)
            # Ensemble: agree -> accept; disagree or one_empty -> needs_human
            if verdict == "agree":
                ens, flag = v_id, False
            else:
                ens, flag = None, True
            gold_hit_v = v_id in gold_ids if gold_ids else None
            gold_hit_o = o_id in gold_ids if gold_ids else None
            gold_hit_e = ens in gold_ids if (gold_ids and ens) else False
            report["pairs"].append({
                "face": fi, "vlm": v_id, "ocr": o_id, "verdict": verdict,
                "ensemble": ens, "needs_human": flag,
                "gold_hit_vlm": gold_hit_v, "gold_hit_ocr": gold_hit_o,
                "gold_hit_ensemble": gold_hit_e,
            })

        # Split by face, 50/50, seed written down. Odd leftover -> hold-out.
        idxs = list(range(len(report["pairs"])))
        rng.shuffle(idxs)
        mid = len(idxs) // 2
        cal, hold = idxs[:mid], idxs[mid:]

        def summarise(subset, name):
            rows = [report["pairs"][i] for i in subset]
            n = len(rows)
            agr = sum(1 for r in rows if r["verdict"] == "agree")
            dis = sum(1 for r in rows if r["verdict"] == "disagree")
            one = sum(1 for r in rows if r["verdict"] == "one_empty")
            both = sum(1 for r in rows if r["verdict"] == "both_empty")
            flag = sum(1 for r in rows if r["needs_human"])
            out = {"split": name, "n": n, "agree": agr, "disagree": dis,
                   "one_empty": one, "both_empty": both,
                   "flag_rate": (flag / n) if n else None}
            if gold_ids:
                def rec(key):
                    hits = sum(1 for r in rows if r[key])
                    return hits, (hits / len(gold_ids) if gold_ids else None)
                # Per-split recall is not a set-recall (a split may not contain
                # every golden id). Report hit count among this split's faces
                # whose VLM/OCR id is in the golden set, over faces that have
                # a gold-comparable id. Also overall set recall on the full run.
                out["vlm_gold_hits"] = sum(1 for r in rows if r["gold_hit_vlm"])
                out["ocr_gold_hits"] = sum(1 for r in rows if r["gold_hit_ocr"])
                out["ens_gold_hits"] = sum(1 for r in rows if r["gold_hit_ensemble"])
                out["ens_agree_and_correct"] = sum(
                    1 for r in rows if r["verdict"] == "agree" and r["gold_hit_ensemble"])
                out["ens_agree_and_wrong"] = sum(
                    1 for r in rows if r["verdict"] == "agree" and r["ensemble"] and not r["gold_hit_ensemble"])
            return out

        report["summary"]["calibrate"] = summarise(cal, "calibrate")
        report["summary"]["holdout"] = summarise(hold, "holdout")
        report["summary"]["all"] = summarise(list(range(len(report["pairs"]))), "all")
        if gold_ids:
            vset = {p["vlm"] for p in report["pairs"] if p["vlm"]}
            oset = {p["ocr"] for p in report["pairs"] if p["ocr"]}
            eset = {p["ensemble"] for p in report["pairs"] if p["ensemble"]}
            report["summary"]["set_recall"] = {
                "n_golden": len(gold_ids),
                "vlm": len(vset & gold_ids) / len(gold_ids),
                "ocr": len(oset & gold_ids) / len(gold_ids),
                "ensemble_agree_only": len(eset & gold_ids) / len(gold_ids),
                "vlm_hit": sorted(vset & gold_ids),
                "ocr_hit": sorted(oset & gold_ids),
            }

    json.dump(report, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(report["summary"], indent=2))
    print(f"seed={a.seed} -> {a.out}")


if __name__ == "__main__":
    main()
