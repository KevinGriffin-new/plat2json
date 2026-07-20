#!/usr/bin/env python3
"""minutes_harvest.py — harvest Surrey council minutes for app dispositions.

Sweeps the Granicus archive (Regular Council – Land Use, Public Hearing,
2018+), downloads every minutes PDF, greps for corpus application numbers
(79XX-XXXX-XX), and classifies the disposition from surrounding text.
Combined with the parcel-fabric signal (a registered plan appearing in
ParcelMap = as-built), this yields a lifecycle label per application:

    built                plan number present in fabric (authoritative)
    approved             minutes show approval/third reading/adoption
    denied               minutes show denial/rejection/withdrawal
    mentioned            appears in minutes, disposition unclear
    unknown              no signal

Results: corpus/surrey_plr/minutes_index.json + a `lifecycle` field per
manifest entry. Minutes PDFs cache under corpus/surrey_minutes/.

    python eval/queue/minutes_harvest.py            # harvest + label
    python eval/queue/minutes_harvest.py --label-only  # skip downloads
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parent.parent.parent
CORPUS = ROOT / "corpus" / "surrey_plr"
CACHE = ROOT / "corpus" / "surrey_minutes"
INDEX = CORPUS / "minutes_index.json"

GRANICUS = "https://surrey.ca.granicus.com"
VIEWS = [1, 2]
UA = {"User-Agent": "Mozilla/5.0"}

APP_RE = re.compile(r"79\d{2}-\d{4}-\d{2}")
DATE_RE = re.compile(
    r"(MONDAY|TUESDAY|WEDNESDAY|THURSDAY|FRIDAY)[,.]?\s+"
    r"([A-Z]+\s+\d{1,2},\s+\d{4})", re.I)

# keyword -> disposition, checked in order (most decisive first)
DISPOSITIONS = [
    (re.compile(r"denied|rejected|defeated|refused", re.I), "denied"),
    (re.compile(r"withdraw", re.I), "withdrawn"),
    (re.compile(r"final adoption|adopted", re.I), "adopted"),
    (re.compile(r"third reading", re.I), "third-reading"),
    (re.compile(r"preliminary layout approval|\bPLA\b"), "pla"),
    (re.compile(r"approved|approval be granted|be approved", re.I), "approved"),
    (re.compile(r"deferred|referred back|tabled", re.I), "deferred"),
]


def fetch(url, binary=False, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    return data if binary else data.decode(errors="replace")


def discover():
    """Yield (doc_key, pdf_url) for every minutes doc in the archive."""
    seen = set()
    for view in VIEWS:
        try:
            html = fetch(f"{GRANICUS}/ViewPublisher.php?view_id={view}")
        except Exception as e:
            print(f"view {view}: {e}")
            continue
        for m in re.finditer(
                r"MinutesViewer\.php\?view_id=\d+&(?:amp;)?clip_id=(\d+)"
                r"&(?:amp;)?doc_id=([0-9a-f-]+)", html):
            clip, doc = m.groups()
            if doc not in seen:
                seen.add(doc)
                yield (f"clip{clip}_{doc[:8]}",
                       f"{GRANICUS}/MinutesViewer.php?view_id=1"
                       f"&clip_id={clip}&doc_id={doc}")


def harvest(label_only=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    if not label_only:
        docs = list(discover())
        print(f"{len(docs)} minutes docs in archive")
        for i, (key, url) in enumerate(docs):
            out = CACHE / f"{key}.pdf"
            if out.exists():
                continue
            try:
                data = fetch(url, binary=True, timeout=120)
                if not data.startswith(b"%PDF"):
                    print(f"[{i+1}/{len(docs)}] {key}: not a PDF, skipped")
                    continue
                out.write_bytes(data)
                print(f"[{i+1}/{len(docs)}] {key}: {len(data)//1024} KB")
                time.sleep(0.3)
            except Exception as e:
                print(f"[{i+1}/{len(docs)}] {key}: {e}")

    # grep the cache
    import fitz
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    corpus_apps = {k for k in manifest
                   if re.fullmatch(r"79\d{2}-\d{4}-00", k)}
    hits = {}
    pdfs = sorted(CACHE.glob("*.pdf"))
    print(f"scanning {len(pdfs)} cached minutes PDFs")
    for pdf in pdfs:
        try:
            doc = fitz.open(pdf)
            text = "\n".join(p.get_text() for p in doc)
        except Exception:
            continue
        dm = DATE_RE.search(text)
        date = dm.group(2) if dm else "?"
        for m in APP_RE.finditer(text):
            app = m.group(0)
            # normalize revision suffix: 7914-0117-01 -> 7914-0117-00
            base = app[:9] + "-00"
            if base not in corpus_apps:
                continue
            ctx = text[max(0, m.start() - 400):m.end() + 400]
            action = "mentioned"
            for pat, name in DISPOSITIONS:
                if pat.search(ctx):
                    action = name
                    break
            hits.setdefault(base, []).append({
                "doc": pdf.name, "date": date, "ref": app,
                "action": action,
                "context": " ".join(ctx.split())[:300],
            })

    INDEX.write_text(json.dumps(hits, indent=1, sort_keys=True))
    print(f"{len(hits)} corpus apps found in minutes -> {INDEX}")

    # lifecycle label: fabric wins, minutes fill in the rest
    rank = ["denied", "withdrawn", "adopted", "third-reading", "approved",
            "pla", "deferred", "mentioned"]
    n = 0
    for app in corpus_apps:
        v = manifest[app]
        val = v.get("plan_number_validation") or {}
        in_fabric = any(isinstance(d, dict) and d.get("status") == "matched"
                        for d in val.values())
        if in_fabric:
            life = "built"
        elif app in hits:
            actions = {h["action"] for h in hits[app]}
            life = next((r for r in rank if r in actions), "mentioned")
        else:
            life = "unknown"
        if v.get("lifecycle") != life:
            v["lifecycle"] = life
            n += 1
    (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=1))
    from collections import Counter
    print("lifecycle changes:", n, "| distribution:",
          dict(Counter(manifest[a].get("lifecycle", "?")
                       for a in corpus_apps)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-only", action="store_true")
    a = ap.parse_args()
    harvest(label_only=a.label_only)
