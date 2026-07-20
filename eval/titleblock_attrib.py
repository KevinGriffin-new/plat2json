#!/usr/bin/env python3
"""titleblock_attrib.py — VLM read of drawing title blocks for firm
attribution, covering the scanned sheets the text-layer harvest can't.

For each fetched app without a confident firm: render the first drawing
page's bottom strip and right edge (the two conventional title-block
homes), send both crops in one call, and ask for the firm name + phone +
email. Phones join VLM reads back to the contact-key clusters from
firm_signatures.py, so OCR'd and VLM'd attributions merge under one name.

    python eval/titleblock_attrib.py [--limit N]
"""
import argparse
import io
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CORPUS = ROOT / "corpus" / "surrey_plr"
SIG = CORPUS / "firm_signatures.json"

import fitz  # noqa: E402
from PIL import Image  # noqa: E402
from nvidia_vlm import vlm_chat_many  # noqa: E402

PROMPT = """These are two edge crops (bottom strip, right edge) of an
engineering/survey drawing sheet. Find the TITLE BLOCK and report the
private firm that prepared the drawing (an engineering, surveying, or
consulting company — NOT the City of Surrey, NOT the client/owner).
Return ONLY JSON: {"firm": "<company name or null>",
"phone": "<digits or null>", "email": "<or null>"}. No prose."""


def norm_name(n):
    n = re.sub(r"\s+", " ", n).strip().rstrip(".")
    n = re.sub(r"\s+(Inc|Ltd|Co|Corp)\.?$", "", n, flags=re.I)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    manifest = json.loads((CORPUS / "manifest.json").read_text())
    sig = json.loads(SIG.read_text()) if SIG.exists() else {"apps": {}, "firm_of": {}}
    vlm = sig.setdefault("vlm_titleblock", {})

    # phone -> canonical firm name from confident clusters
    phone_firm = {}
    for app, firm in sig.get("firm_of", {}).items():
        if firm.startswith("unknown"):
            continue
        for p in sig["apps"].get(app, {}).get("phones", []):
            phone_firm[p] = firm

    todo = []
    for app, v in sorted(manifest.items()):
        if v.get("status") != "fetched" or not re.fullmatch(r"79\d{2}-\d{4}-00", app):
            continue
        if app in vlm:
            continue
        firm = v.get("firm", "")
        if firm and not firm.startswith("unknown"):
            continue
        site = [p for p in (v.get("site_pages") or []) if p != 0]
        pdf = CORPUS / f"PLR_{app}.pdf"
        if not site or not pdf.exists():
            continue
        todo.append((app, site[0], pdf))
    if a.limit:
        todo = todo[:a.limit]
    print(f"apps to attribute: {len(todo)}")

    n_named = 0
    for i, (app, pg, pdf) in enumerate(todo):
        try:
            doc = fitz.open(pdf)
            page = doc[pg]
            r = page.rect
            crops = []
            for clip in (fitz.Rect(0, r.height * 0.78, r.width, r.height),
                         fitz.Rect(r.width * 0.72, 0, r.width, r.height)):
                pix = page.get_pixmap(dpi=a.dpi, clip=clip, colorspace=fitz.csRGB)
                crops.append(Image.open(io.BytesIO(pix.tobytes("png"))))
            ans = vlm_chat_many(crops, PROMPT, max_tokens=300,
                                max_side=2000, temperature=0, timeout=180)
            m = re.search(r"\{.*\}", ans or "", re.DOTALL)
            d = json.loads(m.group(0)) if m else {}
        except Exception as e:
            print(f"[{i+1}/{len(todo)}] {app}: error {str(e)[:80]}")
            continue
        firm = d.get("firm")
        phone = re.sub(r"\D", "", d.get("phone") or "")[-10:] or None
        email = (d.get("email") or "").lower() or None
        # phone joins beat name strings: adopt the cluster's canonical name
        canonical = phone_firm.get(phone) if phone else None
        label = canonical or (norm_name(firm) if firm else None)
        vlm[app] = {"firm_raw": firm, "phone": phone, "email": email,
                    "firm": label}
        if label:
            manifest[app]["firm"] = label
            if phone:
                phone_firm.setdefault(phone, label)
            n_named += 1
        print(f"[{i+1}/{len(todo)}] {app}: {label!r}"
              + (f" (via phone match)" if canonical else ""))
        if (i + 1) % 10 == 0:
            SIG.write_text(json.dumps(sig, indent=1, sort_keys=True))
            (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=1))
        time.sleep(0.3)

    SIG.write_text(json.dumps(sig, indent=1, sort_keys=True))
    (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\n{n_named}/{len(todo)} attributed")
    c = Counter(v.get("firm") for v in manifest.values()
                if isinstance(v, dict) and v.get("firm")
                and not str(v.get("firm")).startswith("unknown"))
    for f, n in c.most_common(12):
        print(f"  {n:3}  {f}")


if __name__ == "__main__":
    main()
