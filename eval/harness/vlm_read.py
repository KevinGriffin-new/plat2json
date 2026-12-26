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

Resumable: each tile's result is saved to _sources/<slug>/_vlm_reads_by_tile.json
as it finishes, and a re-run reads only the tiles that have no saved result, so
a failed or interrupted run costs only the tiles that were not read. A dropped
connection, a timeout, or a busy server is tried twice more before a tile counts
as failed. The combined reads file is rewritten only when every tile succeeded,
so a partial run never replaces a complete one. Saved results are reused only
while the tile files and the read settings (server, prompt, model, image size)
are the same; change either and the sheet is read again from the start.

    # 1. stage tiles (existing step)
    python harness/prep_plan.py <plan.pdf|.png> <slug>
    # 2. blind read on the local VLM (this script); re-run to resume
    python harness/vlm_read.py <slug> --url http://127.0.0.1:8080
    # 3. score (existing step)
    python score/score_run.py <slug>

Stdlib + Pillow only (Pillow already rides with the pipeline). The reader stays
BLIND - it is never given any answer key - so the recall numbers stay honest.
"""
import argparse
import base64
import concurrent.futures as cf
import hashlib
import http.client
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# HTTP statuses that mean "busy or unavailable, try again" rather than a
# request the server will always reject.
RETRY_HTTP = frozenset({429, 500, 502, 503, 504})
# Socket-level failures raised (possibly wrapped in URLError) by urlopen.
NET_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError,
              http.client.HTTPException)
DEFAULT_RETRIES = 2
DEFAULT_BACKOFF = 1.0
CHECKPOINT_EVERY = 25


def load_readplan(slug):
    base = os.path.join(HERE, "_sources", slug)
    rp = os.path.join(base, "_readplan.json")
    if not os.path.exists(rp):
        sys.exit(f"no _readplan.json under {base} - run prep_plan.py {slug} first")
    return base, json.load(open(rp, encoding="utf-8"))


RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "survey_labels",
        "strict": True,
        "schema": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "raw": {"type": "string"},
                    "kind": {"type": "string", "enum": ["bearing", "distance"]},
                },
                "required": ["raw", "kind"],
                "additionalProperties": False,
            },
        },
    },
}

_RAW_FIELD_RE = re.compile(
    r'("raw"\s*:\s*")((?:\\.|[^}\n\r])*?)("\s*(?:,\s*"[a-zA-Z_]+"\s*:|\}))'
)
_OBJ_RE = re.compile(r"\{[^{}]+\}")


def encode_tile(path, max_side, autocontrast=False):
    """PNG -> base64, optionally downscaling the long side (VRAM/quality knob)."""
    from PIL import Image, ImageOps
    im = Image.open(path).convert("RGB")
    if autocontrast:
        im = ImageOps.autocontrast(im, cutoff=1)
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _repair_raw_quotes(text):
    """Escape unescaped double quotes (e.g. arcsecond marks) inside \"raw\" values."""
    def _fix(m):
        val = re.sub(
            r'\\.|"',
            lambda q: r'\"' if q.group(0) == '"' else q.group(0),
            m.group(2),
        )
        return m.group(1) + val + m.group(3)
    return _RAW_FIELD_RE.sub(_fix, text)


def _extract_array_info(text):
    """Pull the JSON array from a VLM reply, returning (items, salvaged).

    Tolerates stray fences/prose, unescaped arcsecond quotes inside \"raw\"
    values, and truncated arrays via object-level regex salvage.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    try:
        v = json.loads(text)
        if isinstance(v, list):
            return v, False
    except json.JSONDecodeError:
        pass
    repaired = _repair_raw_quotes(text)
    if repaired != text:
        try:
            v = json.loads(repaired)
            if isinstance(v, list):
                return v, True
        except json.JSONDecodeError:
            pass
    i, j = text.find("["), text.rfind("]")
    if i != -1 and j > i:
        sub = text[i:j + 1]
        try:
            v = json.loads(sub)
            if isinstance(v, list):
                return v, False
        except json.JSONDecodeError:
            sub_repaired = _repair_raw_quotes(sub)
            if sub_repaired != sub:
                try:
                    v = json.loads(sub_repaired)
                    if isinstance(v, list):
                        return v, True
                except json.JSONDecodeError:
                    pass
    salvaged = []
    for m in _OBJ_RE.finditer(text):
        chunk = m.group(0)
        obj = None
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            fixed = _repair_raw_quotes(chunk)
            if fixed != chunk:
                try:
                    obj = json.loads(fixed)
                except json.JSONDecodeError:
                    pass
        if isinstance(obj, dict) and "raw" in obj:
            salvaged.append(obj)
    if salvaged:
        return salvaged, True
    return [], False


def extract_array(text):
    """Pull the first top-level JSON array from the reply (tolerant of a stray
    fence, prose, unescaped arcsecond quotes, or truncation)."""
    items, _ = _extract_array_info(text)
    return items


def _post_chat(url, payload, timeout):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _is_transient(err):
    """True for a failure worth another attempt: a connection that dropped or
    timed out, or a server that answered busy/unavailable. A refused connection
    (the server is not running) and other HTTP errors are not."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code in RETRY_HTTP
    if isinstance(err, urllib.error.URLError):
        err = err.reason                       # urlopen wraps the socket error
    if isinstance(err, ConnectionRefusedError):
        return False
    return isinstance(err, (TimeoutError, ConnectionError, http.client.HTTPException))


def read_tile(path, prompt_tmpl, url, model, max_side, temp, timeout, *,
              max_tokens=1536, repeat_penalty=1.08, presence_penalty=0.0,
              autocontrast=False, use_schema=True,
              retries=DEFAULT_RETRIES, backoff=DEFAULT_BACKOFF):
    prompt = prompt_tmpl.replace("{tile}", os.path.basename(path))
    b64 = encode_tile(path, max_side, autocontrast=autocontrast)
    payload = {
        "model": model,
        "temperature": temp,
        "max_tokens": max_tokens,
        "repeat_penalty": repeat_penalty,
        "presence_penalty": presence_penalty,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
    }
    if use_schema:
        payload["response_format"] = RESPONSE_SCHEMA
    attempt = 0
    while True:
        try:
            out = _post_chat(url, payload, timeout)
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300].replace("\n", " ")
            if use_schema and e.code in (400, 500) and "response_format" in payload:
                # a server that rejects response_format says so on the first
                # attempt; the same request without it is what works
                sys.stderr.write(
                    f"  WARN {os.path.basename(path)} HTTP {e.code} with "
                    f"response_format ({detail}); retrying without schema\n"
                )
                payload.pop("response_format", None)
                try:
                    out = _post_chat(url, payload, timeout)
                    break
                except urllib.error.HTTPError as e2:
                    e = e2
                    detail = e2.read().decode("utf-8", "replace")[:300].replace("\n", " ")
            err, reason = e, f"HTTP {e.code}"
        except NET_ERRORS as e:
            detail = None
            err, reason = e, type(e).__name__
        if attempt >= retries or not _is_transient(err):
            # surface the server's actual reason (e.g. "model has no vision
            # encoder", CUDA OOM) instead of a bare "500 Internal Server Error"
            raise RuntimeError(f"HTTP {err.code}: {detail}" if detail is not None
                              else f"{type(err).__name__}: {err}") from None
        sys.stderr.write(
            f"  WARN {os.path.basename(path)} {reason}; "
            f"retrying ({attempt + 1}/{retries})\n"
        )
        if backoff:
            time.sleep(backoff * 2 ** attempt)
        attempt += 1
    choice = out["choices"][0]
    finish_reason = choice.get("finish_reason")
    txt = choice["message"]["content"] or ""
    raw_items, salvaged = _extract_array_info(txt)
    clean = []
    for it in raw_items:
        if isinstance(it, dict) and "raw" in it:
            clean.append({"raw": str(it["raw"]),
                          "kind": it.get("kind", "")})
    if finish_reason == "length" or salvaged:
        sys.stderr.write(
            f"  WARN {os.path.basename(path)} finish={finish_reason!r} "
            f"salvaged={salvaged} items={len(clean)}\n"
        )
    return path, clean


def read_settings(args, prompt_tmpl):
    """What a saved tile result depends on. Results are reused only while this
    is unchanged, so a different prompt, model, server or image size never mixes
    reads from two instruments on one sheet."""
    return {
        "url": args.url.rstrip("/"),
        "prompt_sha1": hashlib.sha1(prompt_tmpl.encode("utf-8")).hexdigest(),
        "model": args.model,
        "max_side": args.max_side,
        "temp": args.temp,
        "max_tokens": args.max_tokens,
        "repeat_penalty": args.repeat_penalty,
        "presence_penalty": args.presence_penalty,
        "autocontrast": bool(args.autocontrast),
    }


def load_checkpoint(path, sizes, settings):
    """Per-tile results saved by earlier runs, as {tile basename: items}.

    A saved result counts only for the same tile file (same size) and the same
    read settings; anything else was read from a different image or with a
    different instrument and is left for a fresh read."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, ValueError) as e:
        sys.stderr.write(f"  WARN ignoring unreadable {os.path.basename(path)}: "
                         f"{type(e).__name__}\n")
        return {}
    tiles = saved.get("tiles") if isinstance(saved, dict) else None
    if not isinstance(tiles, dict) or saved.get("settings") != settings:
        return {}
    usable = {}
    for name, entry in tiles.items():
        if (isinstance(entry, dict) and isinstance(entry.get("items"), list)
                and entry.get("size") is not None and entry["size"] == sizes.get(name)):
            usable[name] = entry
    return usable


def save_checkpoint(path, results, settings):
    """Write the per-tile results through a temp file, so an interrupted write
    never leaves a half-written checkpoint."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"version": 1, "settings": settings, "tiles": results}, fh,
                  ensure_ascii=False)
    os.replace(tmp, path)


def union_in_order(results, tiles):
    """The flat reads list score_run.py consumes, in tile order (not completion
    order), so the same tiles always give the same file."""
    return [item for t in tiles for item in results[os.path.basename(t)]["items"]]


def read_all(tiles, worker, checkpoint_path, settings, workers=1,
             every=CHECKPOINT_EVERY, progress=None):
    """Call worker(tile) for every tile without a saved result, saving as
    results arrive (every `every` tiles, and at the end even when tiles fail or
    the run is interrupted), so the next run reads only what is missing.

    `progress(name, items_or_None, error, done, total)` is called for each tile
    attempted this run. Returns (results, failed, attempted): results maps tile
    basename -> {"size", "items"}; failed maps tile basename -> error text.
    """
    sizes = {}
    for t in tiles:
        try:
            sizes[os.path.basename(t)] = os.path.getsize(t)
        except OSError:
            sizes[os.path.basename(t)] = None
    results = load_checkpoint(checkpoint_path, sizes, settings)
    todo = [t for t in tiles if os.path.basename(t) not in results]
    failed = {}
    since_save = 0
    done = 0
    futs = {}
    interrupted = False

    def flush():
        nonlocal since_save
        save_checkpoint(checkpoint_path, results, settings)
        since_save = 0

    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for t in todo:
                futs[ex.submit(worker, t)] = t
            try:
                for fut in cf.as_completed(futs):
                    name = os.path.basename(futs[fut])
                    items, error = None, None
                    try:
                        items = fut.result()
                        results[name] = {"size": sizes[name], "items": items}
                    except Exception as e:  # noqa: BLE001
                        error = failed[name] = f"{type(e).__name__}: {e}"
                    done += 1
                    since_save += 1
                    if since_save >= every:
                        flush()
                    if progress:
                        progress(name, items, error, done, len(todo))
            except KeyboardInterrupt:
                interrupted = True
                for fut in futs:      # tiles not started yet are dropped; the
                    fut.cancel()      # with-block waits for tiles in flight
    finally:
        if todo:
            for fut, t in futs.items():   # keep what a tile in flight returned
                if (fut.done() and not fut.cancelled() and fut.exception() is None
                        and os.path.basename(t) not in results):
                    results[os.path.basename(t)] = {"size": sizes[os.path.basename(t)],
                                                    "items": fut.result()}
            flush()
    if interrupted:
        raise KeyboardInterrupt
    return results, failed, len(todo)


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
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent tiles (match server n_parallel slots; default 1 for 8 GB VRAM)")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1536,
                    help="max completion tokens per tile (default %(default)s)")
    ap.add_argument("--repeat-penalty", type=float, default=1.08,
                    help="repetition penalty passed to llama-server (default %(default)s)")
    ap.add_argument("--presence-penalty", type=float, default=0.0,
                    help="presence penalty passed to llama-server (default %(default)s)")
    ap.add_argument("--autocontrast", action="store_true",
                    help="apply PIL ImageOps.autocontrast(cutoff=1) for faded scans")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--retries", type=int, default=DEFAULT_RETRIES,
                    help="extra attempts per tile after a dropped connection, a "
                         "timeout, or a busy server (default %(default)s)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N tiles (smoke test)")
    ap.add_argument("--prompt-file", default=None,
                    help="override the read prompt (e.g. eval/read_prompt_local.txt); "
                         "default: _readplan.json template, else read_prompt.txt")
    ap.add_argument("--out", default=None)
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
    # per-tile results live beside the combined reads file
    ckpt_path = os.path.splitext(out_path)[0] + "_by_tile.json"
    settings = read_settings(a, prompt_tmpl)

    def read_one(t):
        return read_tile(t, prompt_tmpl, a.url, a.model, a.max_side, a.temp,
                        a.timeout, max_tokens=a.max_tokens,
                        repeat_penalty=a.repeat_penalty,
                        presence_penalty=a.presence_penalty,
                        autocontrast=a.autocontrast, retries=a.retries)[1]

    def show(name, items, error, done, total):
        if error is None:
            print(f"  ok   {name:22s} +{len(items):3d}  ({done}/{total})")
        else:
            print(f"  FAIL {name:22s} {error}")

    print(f"[{a.slug}] {len(tiles)} tiles -> {a.url}  "
          f"(model={a.model}, max_side={a.max_side}, workers={a.workers})")
    try:
        results, failed, attempted = read_all(tiles, read_one, ckpt_path, settings,
                                              workers=a.workers, progress=show)
    except KeyboardInterrupt:
        sys.exit(f"\ninterrupted; results read so far are kept in {ckpt_path} - "
                f"re-run the same command to continue")
    if attempted < len(tiles):
        print(f"  {len(tiles) - attempted} of {len(tiles)} tiles were already read "
              f"(same tiles and settings); {attempted} read this run")

    if failed:
        print(f"\n-> {len(failed)} of {attempted} tile(s) failed; {out_path} was NOT rewritten.")
        print(f"   Results for the other tiles are kept in {ckpt_path}; "
              f"re-run the same command to retry only the failed tiles.")
        sys.exit(1)

    union = union_in_order(results, tiles)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(union, fh, ensure_ascii=False)
    nb = sum(1 for x in union if x["kind"] == "bearing")
    nd = sum(1 for x in union if x["kind"] == "distance")
    print(f"\n-> {out_path}: {len(union)} labels "
          f"({nb} bearings, {nd} distances) from {len(tiles)} tiles, 0 failed")
    print(f"   next: python {os.path.join('score', 'score_run.py')} {a.slug}")


if __name__ == "__main__":
    main()
