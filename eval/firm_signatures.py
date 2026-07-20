#!/usr/bin/env python3
"""firm_signatures.py — attribute PLR apps to firms from machine-readable
signals only (no VLM, no eyes).

Title-block firm names come through OCR garbled ('CitiWast', 'CltiWest'),
but phone numbers, emails, and postal codes survive OCR almost perfectly
and are unique to a firm. So: harvest contact keys + name candidates +
style tokens from every page's text layer, union-find apps that share any
contact key, and name each cluster by its most common name string.

Outputs corpus/surrey_plr/firm_signatures.json and writes a `firm` field
into the manifest for attributed apps.

    python eval/firm_signatures.py
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus" / "surrey_plr"
OUT = CORPUS / "firm_signatures.json"

PHONE = re.compile(r"[Tt]el[:.]?\s*\(?(\d{3})\)?[\s.\-]?(\d{3})[\s.\-]?(\d{4})"
                   r"|(?<!\d)(60[45])[\s.\-](\d{3})[\s.\-](\d{4})(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
POSTAL = re.compile(r"\bV\d[A-Z]\s?\d[A-Z]\d\b")
NAME = re.compile(r"([A-Z][A-Za-z&.'\- ]{2,42}(?:Engineering|Consulting|"
                  r"Consultants|Surveying|Associates|Land Group|Geomatics|"
                  r"Land Surveying))")
STYLE_TOKENS = {
    "address_frontage": re.compile(r"\d{4,5}\s*[-—]\s*\d{2,3}\s+(?:AVE|AVENUE|ST|STREET)", re.I),
    "fut_lot": re.compile(r"FUT\.?\s*LOT", re.I),
    "ha_areas": re.compile(r"\d\.\d{3}\s*ha", re.I),
    "witness_wt": re.compile(r"\d\.\d{3}\s*WT"),
}


def norm_phone(m):
    g = [x for x in m.groups() if x]
    return "".join(g)[-10:]


def main():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    apps = {}
    for app, v in sorted(manifest.items()):
        if v.get("status") != "fetched" or not re.fullmatch(r"79\d{2}-\d{4}-00", app):
            continue
        pdf = CORPUS / f"PLR_{app}.pdf"
        if not pdf.exists():
            continue
        try:
            doc = fitz.open(pdf)
        except Exception:
            continue
        phones, emails, postals, names = set(), set(), set(), Counter()
        fonts, styles = set(), Counter()
        # contacts/names only from the DRAWING pages: PLRs bundle every
        # sub-consultant's report (arborist, geotech...), and shared
        # sub-consultants chain-merge unrelated engineering firms
        site = set(v.get("site_pages") or [])
        for pg in range(len(doc)):
            if pg not in site:
                continue
            try:
                t = doc[pg].get_text()
            except Exception:
                continue
            for m in PHONE.finditer(t):
                phones.add(norm_phone(m))
            for m in EMAIL.finditer(t):
                e = m.group(0).lower()
                # city addresses appear on every report; keep firm-side only
                if not e.endswith("surrey.ca"):
                    emails.add(e)
            for m in POSTAL.finditer(t):
                postals.add(m.group(0).replace(" ", ""))
            for m in NAME.finditer(t):
                names[" ".join(m.group(1).split())] += 1
            for key, pat in STYLE_TOKENS.items():
                n = len(pat.findall(t))
                if n:
                    styles[key] += n
            if pg < 40:
                fonts.update(re.sub(r"^[A-Z]{6}\+", "", f[3])
                             for f in doc[pg].get_fonts())
        apps[app] = {
            "phones": sorted(phones), "emails": sorted(emails),
            "postals": sorted(postals),
            "names": names.most_common(4),
            "fonts": sorted(fonts), "styles": dict(styles),
        }
        print(f"{app}: phones={sorted(phones)} emails={sorted(emails)} "
              f"top_name={names.most_common(1)}")

    # document frequency: keys/names appearing across many apps are city
    # boilerplate (Surrey's own phones, "the Engineering Department"), not
    # firm signatures — drop them before clustering
    df_key, df_name = Counter(), Counter()
    for d in apps.values():
        for pn in set(d["phones"]):
            df_key[("p", pn)] += 1
        for e in set(d["emails"]):
            df_key[("e", e)] += 1
        for z in set(d["postals"]):
            df_key[("z", z)] += 1
        for n, _ in d["names"]:
            df_name[n] += 1
    MAX_DF = 15
    for a, d in apps.items():
        d["phones"] = [x for x in d["phones"] if df_key[("p", x)] <= MAX_DF]
        d["emails"] = [x for x in d["emails"] if df_key[("e", x)] <= MAX_DF]
        d["postals"] = [x for x in d["postals"] if df_key[("z", x)] <= MAX_DF]
        d["names"] = [(n, c) for n, c in d["names"] if df_name[n] <= 40]

    parent = {a: a for a in apps}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    key_owner = {}
    for a, d in apps.items():
        for k in [("p", p) for p in d["phones"]] + \
                 [("e", e) for e in d["emails"]]:
            if k in key_owner:
                union(key_owner[k], a)
            else:
                key_owner[k] = a

    clusters = defaultdict(list)
    for a in apps:
        clusters[find(a)].append(a)

    firms = {}
    for root, members in clusters.items():
        names = Counter()
        for a in members:
            for n, c in apps[a]["names"]:
                names[n] += c
        label = names.most_common(1)[0][0] if names else f"unknown-{root}"
        for a in members:
            firms[a] = label

    OUT.write_text(json.dumps(
        {"apps": apps, "firm_of": firms}, indent=1, sort_keys=True))
    n = 0
    for a, f in firms.items():
        if manifest[a].get("firm") != f:
            manifest[a]["firm"] = f
            n += 1
    (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=1))

    print(f"\n{len(apps)} apps scanned, {len(clusters)} firm clusters, "
          f"{n} manifest updates -> {OUT}")
    by_firm = Counter(firms.values())
    for f, c in by_firm.most_common(15):
        print(f"  {c:3}  {f}")


if __name__ == "__main__":
    main()
