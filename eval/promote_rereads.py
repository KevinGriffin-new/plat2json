#!/usr/bin/env python3
"""promote_rereads.py — fold the routed re-reads into the golden bank
under an explicit, per-app arbitration rule, never blanket-overwrite.

Three reads exist for the audited apps: the pre-router golden (OLD), the
first routed re-read (NEW), and, for the apps whose counts agreed but
areas moved, a tie-break read (TB). The count probe on each kept sheet is
an independent fourth signal for "how many lots".

Decision per app:
  * counts agree (OLD == NEW) and no areas moved  -> keep OLD, nothing to do
  * NEW matches the probe and OLD does not         -> promote NEW
  * OLD matches the probe and NEW does not         -> keep OLD (deficient re-read)
  * counts agree but areas moved                   -> per-lot best-of-three
                                                      across OLD/NEW/TB;
                                                      a value two reads agree
                                                      on wins, else prefer the
                                                      value printed in the
                                                      text layer, else OLD.
  * anything else                                  -> left for review, untouched

Writes nothing unless --apply is given. With --apply, the chosen golden
replaces eval/goldens/plr_<app>.printed_areas.json and a decision log is
written to eval/goldens/_promotion_log.json.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDENS = ROOT / "eval" / "goldens"
NEW_DIR = ROOT / "eval" / "goldens_routed"
TB_DIR = ROOT / "eval" / "goldens_tiebreak"
CORPUS = ROOT / "corpus" / "surrey_plr"
LOG = GOLDENS / "_promotion_log.json"

BACKUP = None  # set via --old


def load(p):
    d = json.loads(Path(p).read_text())
    return {x["id"]: x["area"] for x in d.get("parcels", [])}, d


def probe_of(doc):
    counts = doc.get("_provenance", {}).get("page_lot_counts", {})
    return max([c for c in counts.values() if isinstance(c, int)] or [0])


def printed_forms(v):
    return {f"{v:.0f}", f"{v:.1f}", f"{v:g}"}


def page_text(app, doc):
    import fitz
    pages = [int(k) for k, c in
             doc.get("_provenance", {}).get("page_lot_counts", {}).items() if c]
    pdf = CORPUS / f"PLR_{app}.pdf"
    if not pdf.exists():
        return ""
    d = fitz.open(pdf)
    return re.sub(r"[\s,]", "", " ".join(d[p].get_text() for p in pages))


def best_of_three(old, new, tb, txt):
    """Per-lot value: majority of the three reads, else printed, else OLD."""
    parcels, notes = [], {}
    for lot in sorted(set(old) | set(new), key=lambda s: (len(s), s)):
        vals = [d.get(lot) for d in (old, new, tb) if lot in d]
        # a value two reads share (within 0.5 m2) wins
        chosen, why = None, ""
        for i, v in enumerate(vals):
            if v is None:
                continue
            agree = sum(1 for w in vals if w is not None and abs(w - v) <= 0.5)
            if agree >= 2:
                chosen, why = v, f"{agree}/3 reads agree"
                break
        if chosen is None:
            printed = [v for v in vals if v is not None
                       and any(s in txt for s in printed_forms(v))]
            if printed:
                chosen, why = printed[0], "printed in text layer"
            elif lot in old:
                chosen, why = old[lot], "no majority; kept OLD"
            elif vals:
                chosen, why = next(v for v in vals if v is not None), "only source"
        if chosen is not None:
            parcels.append({"id": lot, "area": chosen})
            notes[lot] = why
    return parcels, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="backup dir of pre-router goldens")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    oldd = Path(a.old)

    log = {}
    for np_ in sorted(NEW_DIR.glob("plr_*.printed_areas.json")):
        app = np_.name[len("plr_"):-len(".printed_areas.json")]
        op = oldd / np_.name
        if not op.exists():
            continue
        old, _ = load(op)
        new, newdoc = load(np_)
        probe = probe_of(newdoc)
        moved = [k for k in set(old) & set(new) if abs(old[k] - new[k]) > 0.5]

        tbp = TB_DIR / np_.name
        # `parcels` is the lot list to write, or None to leave the bank as-is
        parcels, notes = None, {}
        if len(old) == len(new) and moved and tbp.exists():
            tb, _ = load(tbp)
            txt = page_text(app, newdoc)
            parcels, notes = best_of_three(old, new, tb, txt)
            decision = "best-of-three"
        elif len(new) == probe and len(old) != probe:
            decision, parcels = "promote-new", newdoc["parcels"]
        elif len(old) == probe and len(new) != probe:
            decision = "keep-old"
        elif len(old) == len(new) and not moved:
            decision = "identical"
        else:
            decision = "review"

        log[app] = {"decision": decision, "old_n": len(old),
                    "new_n": len(new), "probe": probe,
                    "moved_lots": moved, "notes": notes}
        print(f"{app:16} {decision:14} old={len(old):3} new={len(new):3} "
              f"probe={probe:3} moved={len(moved)}")

        if a.apply and parcels is not None:
            gp = GOLDENS / np_.name
            g = json.loads(gp.read_text())
            g["parcels"] = parcels
            g.setdefault("_provenance", {})["router_promotion"] = decision
            gp.write_text(json.dumps(g, indent=1))

    n = {}
    for v in log.values():
        n[v["decision"]] = n.get(v["decision"], 0) + 1
    print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(n.items())))
    if a.apply:
        LOG.write_text(json.dumps(log, indent=1, sort_keys=True))
        print(f"wrote {LOG.relative_to(ROOT)}")
    else:
        print("dry run — pass --apply to write")


if __name__ == "__main__":
    main()
