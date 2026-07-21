#!/usr/bin/env python3
"""router_audit.py — score existing goldens against the sheet-discipline
router, so the ones read off non-lot-bearing sheets can be quarantined.

The router (eval/sheet_discipline.py) decides which sheets a lot read may
run on. Goldens already in the bank were read before it existed, so some
of them came off landscape, architectural or city-GIS sheets. This does
not re-read anything; it just reports which goldens rest on sheets the
router now rejects.

    python eval/router_audit.py            # summary
    python eval/router_audit.py --write    # bank eval/goldens/_router_audit.json

Two tiers:
  invalid  — every sheet the golden could have come from is rejected, so
             the read has no lot-bearing source at all. Verified by hand
             on two cases: the areas were real numbers lifted off the
             wrong objects (per-building coverage rows; adjacent parcels'
             hectare labels), not invented values.
  suspect  — some sheets rejected, some kept: the golden may be a mix of
             a genuine read and matter drawn off a decorative sheet.
             Needs a re-read with the router on before it can be trusted.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CORPUS = ROOT / "corpus" / "surrey_plr"
GOLDENS = ROOT / "eval" / "goldens"
OUT = GOLDENS / "_router_audit.json"

from eval.sheet_discipline import lot_read_pages, load_store  # noqa: E402


def audit():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    store = load_store()
    rows = {}
    for p in sorted(GOLDENS.glob("plr_*.printed_areas.json")):
        app = p.name[len("plr_"):-len(".printed_areas.json")]
        if app not in manifest:
            continue
        orig = [q for q in (manifest[app].get("site_pages") or []) if q != 0]
        if not orig:
            continue
        kept = lot_read_pages(app, manifest, store=store)
        dropped = [q for q in orig if q not in kept]
        if not dropped:
            continue
        n_lots = len(json.loads(p.read_text()).get("parcels", []))
        rows[app] = {
            "golden": p.name, "lots": n_lots,
            "pages": orig, "kept": kept, "dropped": dropped,
            "dropped_as": {str(q): (store.get(f"{app}#{q}") or {}).get("discipline")
                           for q in dropped},
            "tier": "invalid" if not kept else "suspect",
        }
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = audit()
    inv = {k: v for k, v in rows.items() if v["tier"] == "invalid"}
    sus = {k: v for k, v in rows.items() if v["tier"] == "suspect"}
    print(f"invalid (no lot-bearing sheet): {len(inv)} goldens, "
          f"{sum(v['lots'] for v in inv.values())} lots")
    for k, v in sorted(inv.items()):
        print(f"   {k}: {v['lots']:4} lots  {v['dropped_as']}")
    print(f"\nsuspect (mixed surface): {len(sus)} goldens, "
          f"{sum(v['lots'] for v in sus.values())} lots")
    for k, v in sorted(sus.items()):
        print(f"   {k}: {v['lots']:4} lots  "
              f"{len(v['dropped'])}/{len(v['pages'])} sheets dropped")
    if a.write:
        OUT.write_text(json.dumps(rows, indent=1, sort_keys=True))
        print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
