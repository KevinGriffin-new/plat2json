#!/usr/bin/env python3
"""vlm_read.py - run the blind tile read on a LOCAL VLM (llama.cpp server).

Fills the slot the eval harness left for an "external VLM": instead of fanning
read_prompt.txt out to cloud subagents one tile at a time, this points the SAME
fixed instrument at a local llama.cpp `llama-server` running a vision model
(e.g. Qwen2.5-VL), so the blind read is free, offline, and batchable.

It reads the tiles prep_plan.py already staged, sends each (with read_prompt) to
the OpenAI-compatible /v1/chat/completions endpoint, and writes the UNION of the
per-tile JSON arrays to _sources/<slug>/_vlm_reads.json - the exact file
score_run.py consumes. Nothing else in the repo changes.

    # 1. stage tiles (existing step)
    python harness/prep_plan.py <plan.pdf|.png> <slug>
    # 2. blind read on the local VLM (this script)
    python harness/vlm_read.py <slug> --url http://127.0.0.1:8080
    # 3. score (existing step)
    python score/score_run.py <slug>

Stdlib + Pillow only (Pillow already rides with the pipeline). The reader stays
BLIND - it is never given any answer key - so the recall numbers stay honest.
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom_crops as GC


def load_readplan(slug):
    base = os.path.join(HERE, "_sources", slug)
    rp = os.path.join(base, "_readplan.json")
    if not os.path.exists(rp):
        sys.exit(f"no _readplan.json under {base} - run prep_plan.py {slug} first")
    return base, json.load(open(rp, encoding="utf-8"))



def tile_path(t):
    return t["path"] if isinstance(t, dict) else t


def tile_page_box(t, plan):
    if isinstance(t, dict) and t.get("box_on_page"):
        return t["box_on_page"]
    return None


def page_height_pt(pdf_path, page):
    try:
        import fitz
        return fitz.open(pdf_path)[page].rect.height
    except Exception:
        return None


def line_angle_for_tile(t, plan, geom):
    box = tile_page_box(t, plan)
    if not box or not geom:
        return None
    pdf = plan.get("input")
    page = plan.get("page", 0)
    dpi = plan.get("dpi", 300)
    scale = plan.get("scale", 250.0)
    h_pt = page_height_pt(pdf, page) if pdf else None
    if h_pt is None:
        return None
    segs = GC.segs_in_rect(geom.get("lines") or [], box, h_pt, dpi, scale)
    return GC.dominant_line_angle_deg(segs)


def encode_array(arr, max_side):
    from PIL import Image
    im = Image.fromarray(arr).convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def post_chat(b64, prompt, url, model, temp, timeout):
    body = json.dumps({
        "model": model,
        "temperature": temp,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
    }).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300].replace("\n", " ")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from None
    txt = out["choices"][0]["message"]["content"]
    clean = []
    for it in extract_array(txt):
        if isinstance(it, dict) and "raw" in it:
            clean.append({"raw": str(it["raw"]),
                          "kind": it.get("kind", ""),
                          "rotated": bool(it.get("rotated", False))})
    return clean, txt


def encode_tile(path, max_side):
    """PNG -> base64, optionally downscaling the long side (VRAM/quality knob)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_array(text):
    """Pull the first top-level JSON array from the reply (tolerant of a stray
    fence or prose, though read_prompt.txt forbids both)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    try:
        v = json.loads(text)
        return v if isinstance(v, list) else []
    except json.JSONDecodeError:
        pass
    i, j = text.find("["), text.rfind("]")
    if i != -1 and j > i:
        try:
            v = json.loads(text[i:j + 1])
            return v if isinstance(v, list) else []
        except json.JSONDecodeError:
            return []
    return []


def read_tile(path, prompt_tmpl, url, model, max_side, temp, timeout):
    prompt = prompt_tmpl.replace("{tile}", os.path.basename(path))
    b64 = encode_tile(path, max_side)
    clean, _txt = post_chat(b64, prompt, url, model, temp, timeout)
    return path, clean


def read_tile_rotate_retry(tile, prompt_tmpl, url, model, max_side, temp, timeout,
                           plan=None, geom=None):
    """First-pass at the native crop; if the read is empty or fails format
    checks, deskew to the nearest line direction and retry +/-90/180.

    Returns (path, final_items, trace) where trace records every attempt so
    first-pass vs retry can be scored separately.
    """
    import numpy as np
    from PIL import Image
    path = tile_path(tile)
    prompt = prompt_tmpl.replace("{tile}", os.path.basename(path))
    b64 = encode_tile(path, max_side)
    first, _ = post_chat(b64, prompt, url, model, temp, timeout)
    trace = [{"tag": "orig", "n": len(first), "n_valid": GC.count_valid_items(first),
              "items": first}]
    best = first
    best_n = GC.count_valid_items(first)
    if not GC.is_weak_course_read(first):
        return path, best, trace
    # Weak first pass: try deskewed variants (skip orig, already done).
    arr = np.asarray(Image.open(path).convert("L"))
    ang = line_angle_for_tile(tile, plan or {}, geom or {})
    for tag, im in GC.rotation_variants(arr, ang):
        if tag == "orig":
            continue
        b64 = encode_array(im, max_side)
        items, _ = post_chat(b64, prompt, url, model, temp, timeout)
        for it in items:
            it["rotated"] = True
            it["rotate_tag"] = tag
        n = GC.count_valid_items(items)
        trace.append({"tag": tag, "n": len(items), "n_valid": n, "line_angle": ang})
        if n > best_n:
            best, best_n = items, n
        if not GC.is_weak_course_read(items) and n >= best_n:
            # Keep going only if a later variant is strictly better; a
            # valid read already beats an empty first pass.
            pass
    return path, best, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--url", default="http://127.0.0.1:8080",
                    help="llama-server base url (default %(default)s)")
    ap.add_argument("--model", default="qwen2.5-vl",
                    help="model name (arbitrary for llama.cpp)")
    ap.add_argument("--max-side", type=int, default=896,
                    help="downscale each tile's long side to N px (VRAM/quality/speed knob). "
                         "Default 896 = the efficient operating point from the R-RES sweep: "
                         "recall is flat 768-1100 for both 7B and 32B (7B distance recall "
                         "actually peaks at 896), so >896 just costs time; <640 cliffs the 7B")
    ap.add_argument("--workers", type=int, default=4,
                    help="concurrent tiles (match server n_parallel slots)")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N tiles (smoke test)")
    ap.add_argument("--prompt-file", default=None,
                    help="override the read prompt (e.g. eval/read_prompt_local.txt); "
                         "default: _readplan.json template, else read_prompt.txt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rotate-retry", action="store_true",
                    help="if a tile's first read is empty or fails format checks, "
                         "deskew to the nearest plat2json line direction (and "
                         "+/-90/180) and keep the best-validated read. Forces "
                         "workers=1 (single-slot server).")
    a = ap.parse_args()

    base, plan = load_readplan(a.slug)
    tiles = plan.get("tiles", [])
    if a.limit:
        tiles = tiles[:a.limit]
    if not tiles:
        sys.exit("no tiles in _readplan.json")
    if a.prompt_file:
        prompt_tmpl = open(a.prompt_file, encoding="utf-8").read()
    else:
        prompt_tmpl = plan.get("read_prompt_template") or \
            open(os.path.join(HERE, "..", "read_prompt.txt"), encoding="utf-8").read()
    out_path = a.out or os.path.join(base, "_vlm_reads.json")
    first_path = os.path.splitext(out_path)[0] + ".first.json"

    workers = 1 if a.rotate_retry else a.workers
    geom = None
    if a.rotate_retry and plan.get("plat2json") and os.path.exists(plan["plat2json"]):
        try:
            geom = json.load(open(plan["plat2json"], encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"  [rotate-retry] could not load plan geometry: {e}")

    print(f"[{a.slug}] {len(tiles)} tiles -> {a.url}  "
          f"(model={a.model}, max_side={a.max_side}, workers={workers}"
          f"{', rotate-retry' if a.rotate_retry else ''})")
    union, first_union, done, failed, n_retried, n_improved = [], [], 0, 0, 0, 0
    traces = []
    # Sequential when rotate-retry is on (single VLM slot). Otherwise the
    # existing thread pool, still typically workers=1 on 8 GB.
    def _one(t):
        if a.rotate_retry:
            return read_tile_rotate_retry(t, prompt_tmpl, a.url, a.model,
                                          a.max_side, a.temp, a.timeout,
                                          plan=plan, geom=geom)
        path, items = read_tile(tile_path(t), prompt_tmpl, a.url, a.model,
                                a.max_side, a.temp, a.timeout)
        return path, items, [{"tag": "orig", "n": len(items),
                              "n_valid": GC.count_valid_items(items)}]

    if workers <= 1:
        results = []
        for t in tiles:
            try:
                results.append((t, _one(t), None))
            except Exception as e:  # noqa: BLE001
                results.append((t, None, e))
    else:
        results = []
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_one, t): t for t in tiles}
            for fut in cf.as_completed(futs):
                t = futs[fut]
                try:
                    results.append((t, fut.result(), None))
                except Exception as e:  # noqa: BLE001
                    results.append((t, None, e))

    for t, got, err in results:
        name = os.path.basename(tile_path(t))
        if err is not None:
            failed += 1
            print(f"  FAIL {name:22s} {type(err).__name__}: {err}")
            continue
        path, items, trace = got
        first_items = trace[0]["items"] if trace and "items" in trace[0] else items
        first_union.extend(first_items)
        union.extend(items)
        done += 1
        first_n = GC.count_valid_items(first_items)
        final_n = GC.count_valid_items(items)
        if len(trace) > 1:
            n_retried += 1
            if final_n > first_n:
                n_improved += 1
        traces.append({"tile": name, "trace": [
            {k: v for k, v in tr.items() if k != "items"} for tr in trace
        ]})
        print(f"  ok   {name:22s} +{len(items):3d} (valid {final_n}"
              f"{'' if final_n == first_n else f', first {first_n}'})  "
              f"({done}/{len(tiles)})")

    json.dump(union, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    if a.rotate_retry:
        json.dump(first_union, open(first_path, "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(traces, open(os.path.splitext(out_path)[0] + ".retry_trace.json",
                               "w", encoding="utf-8"), indent=1)
    nb = sum(1 for x in union if x["kind"] == "bearing")
    nd = sum(1 for x in union if x["kind"] == "distance")
    print(f"\n-> {out_path}: {len(union)} labels "
          f"({nb} bearings, {nd} distances) from {done} tiles, {failed} failed")
    if a.rotate_retry:
        print(f"   rotate-retry: {n_retried} tiles retried, {n_improved} improved; "
              f"first pass also at {first_path}")
    print(f"   next: python {os.path.join('score', 'score_run.py')} {a.slug}")


if __name__ == "__main__":
    main()
