#!/usr/bin/env python3
"""golden_labeller.py — Streamlit human-verification queue for blind goldens.

Shows each printed-areas golden beside renders of the pages it was read from,
plus audit signals (uniform-area fraction, sequential lot range, count-probe
disagreement). One click records approve / reject / flag with an optional
note. Verdicts land in eval/goldens/_verifications.json — the golden files
themselves are never touched.

    streamlit run eval/golden_labeller.py
"""
import glob
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
GOLDENS = ROOT / "eval" / "goldens"
CORPUS = ROOT / "corpus" / "surrey_plr"
VERDICTS_PATH = GOLDENS / "_verifications.json"


def load_verdicts():
    if VERDICTS_PATH.exists():
        return json.loads(VERDICTS_PATH.read_text())
    return {}


def save_verdict(app, verdict, note, golden, category=None):
    v = load_verdicts()
    v[app] = {
        "verdict": verdict,
        "note": note,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_lots": len(golden["parcels"]),
        "reader": golden.get("_provenance", {}).get("reader", "?"),
    }
    if category:
        v[app]["category"] = category
    VERDICTS_PATH.write_text(json.dumps(v, indent=1, sort_keys=True))


# categories a golden can be reclassified into — cases the current
# single-family printed-areas protocol doesn't fit
CATEGORIES = [
    "multi-unit townhome",
    "proposed subdivision over existing lots",
    "other (see note)",
]


def audit_signals(golden):
    """Return list of (severity, text) audit flags for a golden."""
    parcels = golden["parcels"]
    out = []
    areas = [p["area"] for p in parcels]
    if not areas:
        return [("err", "empty parcel list")]
    top, n = Counter(areas).most_common(1)[0]
    if n >= 3 and n / len(areas) > 0.5:
        sev = "err" if n / len(areas) >= 0.9 else "warn"
        out.append((sev, f"{n}/{len(areas)} lots share area {top}"))
    lots = sorted(int(p["id"].split()[1]) for p in parcels)
    if len(lots) >= 20 and lots == list(range(lots[0], lots[-1] + 1)):
        out.append(("warn", f"perfectly sequential {lots[0]}..{lots[-1]}"))
    # parent-lot leakage: 1-3 huge outliers whose combined area roughly
    # equals everything else (parent ≈ children + roads) are usually the
    # existing lots from the title's legal description ("LOTS 29 AND 30")
    med = sorted(areas)[len(areas) // 2]
    outliers = [(p["id"], p["area"]) for p in parcels if p["area"] > 5 * med]
    if 1 <= len(outliers) <= 3 and len(parcels) - len(outliers) >= 4:
        rest = sum(a for a in areas) - sum(a for _, a in outliers)
        ratio = rest / sum(a for _, a in outliers)
        if 0.4 <= ratio <= 1.3:
            ids = ", ".join(i for i, _ in outliers)
            out.append(("warn",
                        f"{ids} are >5× median and ≈ sum of the rest — "
                        f"likely parent lots from the legal description"))

    big = sorted(a for a in areas if a >= 10000)
    if len(big) >= 3 and big[-1] - big[0] < 100:
        out.append(("err",
                    f"{len(big)} areas in a tight band {big[0]:.0f}–"
                    f"{big[-1]:.0f} — look like street addresses, not m²"))
    counts = golden.get("_provenance", {}).get("page_lot_counts", {})
    # pages overlap (the same lots often appear on several sheets), so
    # compare against the best single page, never the sum
    probe_best = max(counts.values()) if counts else 0
    if counts and probe_best == 0 and len(parcels) >= 10:
        out.append(("err", f"count probe saw 0 lots; list read {len(parcels)}"))
    elif counts and abs(probe_best - len(parcels)) > max(3, len(parcels) // 3):
        out.append(("warn",
                    f"count probe best page says {probe_best} vs "
                    f"{len(parcels)} read"))
    return out


@st.cache_data(show_spinner=False)
def load_manifest():
    return json.loads((CORPUS / "manifest.json").read_text())


@st.cache_data(show_spinner=False)
def render_page(pdf_path, page_idx, dpi, highlight_json=None):
    """Render a page; if highlight_json (the golden's parcels) is given,
    box every text-layer token matching a banked lot number (blue) or a
    banked area value in m2 or ha form (green)."""
    import io

    import fitz
    from PIL import Image, ImageDraw
    doc = fitz.open(pdf_path)
    if page_idx >= len(doc):
        return None
    pix = doc[page_idx].get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
    if not highlight_json:
        return pix.tobytes("png")

    parcels = json.loads(highlight_json)
    lot_tokens = {p["id"].split()[1] for p in parcels}
    area_ints = {str(int(p["area"])) for p in parcels}

    area_vals = [p["area"] for p in parcels]

    def is_area_match(word, digits):
        """Token matches a banked area. A token that parses as a clean
        decimal number is compared NUMERICALLY ('34.0' is 34, never area
        340). Digit-concat matching (exact, or area + <=2 decimals:
        '15017-68', '756m1') is for OCR-mangled tokens only."""
        clean = word.strip().rstrip("m'²¹\"").rstrip("m2").strip()
        if re.fullmatch(r"\d+\.\d+", clean):
            v = float(clean)
            return any(abs(v - a) < 0.5 for a in area_vals)
        for t in area_ints:
            if digits == t:
                return True
            if digits.startswith(t) and 1 <= len(digits) - len(t) <= 2:
                return True
        return False

    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    draw = ImageDraw.Draw(img)
    s = dpi / 72.0
    words = doc[page_idx].get_text("words")
    for i, (x0, y0, x1, y1, word, *_) in enumerate(words):
        w = word.strip()
        digits = "".join(c for c in w if c.isdigit())
        box = [x0 * s - 4, y0 * s - 4, x1 * s + 4, y1 * s + 4]
        if digits and is_area_match(w, digits):
            draw.rectangle(box, outline=(0, 170, 0), width=3)
        elif w in lot_tokens and len(w) <= 3:
            # only when preceded by singular LOT on the same line — bare
            # digits live in title blocks, dates, and dimensions, and
            # plural "LOTS 29 AND 30" is a legal description, not a label
            if i > 0:
                px0, py0, px1, py1, pw, *_ = words[i - 1]
                same_line = abs((py0 + py1) / 2 - (y0 + y1) / 2) < (y1 - y0)
                # legal-description grammar, not a parcel label:
                # "...OF LOT 1 SECTION/PLAN/BLOCK..." (titles, certificates)
                nxt = (words[i + 1][4].strip().upper()
                       if i + 1 < len(words) else "")
                before_lot = (words[i - 2][4].strip().upper()
                              if i >= 2 else "")
                legalese = (nxt in ("SECTION", "BLOCK", "TOWNSHIP",
                                    "DISTRICT", "PLAN", "EXCEPT", "GROUP",
                                    "OF", "AND", "NWD")
                            or before_lot == "OF")
                if pw.strip().upper() == "LOT" and same_line and not legalese:
                    draw.rectangle([px0 * s - 4, py0 * s - 4,
                                    x1 * s + 4, y1 * s + 4],
                                   outline=(30, 80, 255), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


st.set_page_config(page_title="golden labeller", layout="wide")

golden_files = sorted(glob.glob(str(GOLDENS / "plr_79*.printed_areas.json")))
apps = [re.search(r"plr_(.+)\.printed_areas", f).group(1) for f in golden_files]
verdicts = load_verdicts()

st.sidebar.title("golden labeller")
queue = st.sidebar.radio(
    "queue", ["unverified", "flagged", "rejected", "approved",
              "reclassified", "all"])
dpi = st.sidebar.slider("render dpi", 100, 300, 160, 20)
done = sum(1 for a in apps if a in verdicts)
st.sidebar.progress(done / max(1, len(apps)),
                    text=f"{done}/{len(apps)} verified")

QUEUE_VERDICT = {"approved": "approve", "rejected": "reject",
                 "flagged": "flag", "reclassified": "reclassify"}

def in_queue(app):
    v = verdicts.get(app, {}).get("verdict")
    if queue == "unverified":
        return v is None
    if queue == "all":
        return True
    return v == QUEUE_VERDICT[queue]

queue_apps = [a for a in apps if in_queue(a)]
if not queue_apps:
    st.success(f"queue '{queue}' is empty 🎉")
    st.stop()

if "pos" not in st.session_state:
    st.session_state.pos = 0
st.session_state.pos = min(st.session_state.pos, len(queue_apps) - 1)
idx = st.session_state.pos
app = queue_apps[idx]
golden = json.loads(Path(GOLDENS / f"plr_{app}.printed_areas.json").read_text())
prov = golden.get("_provenance", {})

left, right = st.columns([1, 2], gap="medium")

with left:
    n1, n2, n3 = st.columns([1, 2, 1])
    if n1.button("◀ prev", use_container_width=True,
                 disabled=idx == 0):
        st.session_state.pos = idx - 1
        st.rerun()
    n2.markdown(f"<div style='text-align:center;padding-top:6px'>"
                f"<b>{idx + 1} / {len(queue_apps)}</b> in queue</div>",
                unsafe_allow_html=True)
    if n3.button("skip ▶", use_container_width=True,
                 disabled=idx >= len(queue_apps) - 1):
        st.session_state.pos = idx + 1
        st.rerun()
    st.subheader(app)
    st.caption(f"reader: {prov.get('reader', '?')} · "
               f"protocol: {prov.get('protocol', '?')}")
    man_entry = load_manifest().get(app, {})
    life = man_entry.get("lifecycle")
    if life == "built":
        st.success("🏗️ **built** — plan registered in the parcel fabric; "
                   "this drawing became as-built reality")
    elif life in ("denied", "withdrawn"):
        st.error(f"🚫 **{life}** per council minutes — "
                 "proposal never became reality")
    elif life and life != "unknown":
        st.info(f"📋 council status: **{life}** (minutes) — "
                "not yet confirmed in parcel fabric")
    cc_p = GOLDENS / "_closure_check.json"
    if cc_p.exists():
        cc = json.loads(cc_p.read_text()).get(app)
        if cc:
            n_v, n_l = cc["n_verified"], cc["n_lots"]
            msg = (f"closure check: **{n_v}/{n_l}** lots closure-verified "
                   f"({cc['n_read']} read)")
            (st.success if n_v == n_l and n_l else
             st.info if n_v else st.warning)(msg)
            with st.expander("per-lot closure results"):
                st.dataframe(
                    [{"lot": k, **v} for k, v in cc["lots"].items()],
                    hide_index=True)
    fc_p = GOLDENS / "_fabric_check.json"
    if fc_p.exists():
        fc = json.loads(fc_p.read_text()).get(app)
        if fc:
            msg = (f"fabric check vs {fc['plan']}: **{fc['verdict']}** — "
                   f"{fc['matched']}/{fc['n_golden']} lots within tolerance "
                   f"({fc['n_fabric']} fabric parcels, median err "
                   f"{fc['median_rel_err_pct']}%)")
            (st.success if fc["verdict"] == "pass" else
             st.warning if fc["verdict"] == "warn" else st.error)(msg)
            with st.expander("area pairs (golden → nearest fabric)"):
                st.dataframe(
                    [{"golden m²": a, "fabric m²": f,
                      "Δ m²": d} for a, f, d in fc["pairs_sample"]],
                    height=260, hide_index=True)
    mindex_p = CORPUS / "minutes_index.json"
    if mindex_p.exists():
        mindex = json.loads(mindex_p.read_text())
        if app in mindex:
            with st.expander(f"council minutes mentions "
                             f"({len(mindex[app])})"):
                for h in mindex[app]:
                    st.caption(f"**{h['date']}** · {h['action']} · "
                               f"{h['ref']} · {h['doc']}")
                    st.text(h["context"])
    if man_entry.get("dev_type") == "multi-unit-townhome":
        st.warning("🏘️ **multi-unit townhome** — sheet shows units in "
                   "buildings, not fee-simple lots; lot/area semantics "
                   "differ (evidence: "
                   + ", ".join(man_entry.get("dev_type_evidence", [])) + ")")
    for sev, txt in audit_signals(golden):
        (st.error if sev == "err" else st.warning)(txt)
    prev = verdicts.get(app)
    if prev:
        st.info(f"current verdict: **{prev['verdict']}**"
                + (f" ({prev['category']})" if prev.get("category") else "")
                + f" at {prev['at']}"
                + (f" — {prev['note']}" if prev.get("note") else ""))

    st.metric("lots", len(golden["parcels"]))
    st.dataframe(
        [{"lot": p["id"], "area m²": p["area"]} for p in golden["parcels"]],
        height=380, hide_index=True)
    if prov.get("page_lot_counts"):
        st.caption("count probe: " + " · ".join(
            f"page {p} → {c} lots"
            for p, c in prov["page_lot_counts"].items()))

    note = st.text_input("note (optional)", key=f"note_{app}")
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("✅ approve", use_container_width=True, key=f"a_{app}"):
        save_verdict(app, "approve", note, golden)
        st.rerun()
    if c2.button("🚩 flag", use_container_width=True, key=f"f_{app}"):
        save_verdict(app, "flag", note, golden)
        st.rerun()
    if c3.button("❌ reject", use_container_width=True, key=f"r_{app}"):
        save_verdict(app, "reject", note, golden)
        st.rerun()
    cat = c4.selectbox("category", CATEGORIES, key=f"cat_{app}",
                       label_visibility="collapsed")
    if c4.button("🏘️ reclassify", use_container_width=True, key=f"c_{app}"):
        save_verdict(app, "reclassify", note, golden, category=cat)
        st.rerun()

with right:
    pdf = CORPUS / f"PLR_{app}.pdf"
    if not pdf.exists():
        st.error(f"PDF missing: {pdf}")
    else:
        pages = [int(k) for k in prov.get("page_lot_counts", {})]
        if not pages:
            man = json.loads((CORPUS / "manifest.json").read_text())
            pages = [p for p in man.get(app, {}).get("site_pages", []) if p != 0]
        imagery = sorted(glob.glob(str(GOLDENS / "imagery" / f"{app}.*.png")))
        if imagery:
            with st.expander("🛰️ satellite overlay — fabric rings on "
                             "Esri World Imagery", expanded=False):
                for im in imagery:
                    plan = Path(im).name.split(".")[1]
                    st.caption(f"plan {plan}")
                    st.image(im, use_container_width=True)
        hl = st.checkbox("🔍 highlight reader hits — "
                         "blue = banked lot number, green = banked area",
                         value=True)
        hl_json = json.dumps(golden["parcels"]) if hl else None
        tabs = st.tabs([f"page {p}" for p in pages]) if pages else []
        for tab, pg in zip(tabs, pages):
            with tab:
                png = render_page(str(pdf), pg, dpi, hl_json)
                if png is None:
                    st.error(f"page {pg} out of range")
                else:
                    st.image(png, use_container_width=True)
