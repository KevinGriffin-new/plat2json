#!/usr/bin/env python3
"""nvidia_vlm.py - adapter for hosted VL endpoints (NVIDIA NIM + OpenRouter).

Wraps OpenAI-compatible chat endpoints as a drop-in replacement for the
local llama.cpp server, so vlm_read.py and the corpus batch scripts can
use the 397B Qwen on a hosted endpoint instead of the 7B on
workstation-lewis.

Providers are tried in order (NVIDIA first, then OpenRouter) with
automatic failover on HTTP errors and timeouts. Set VLM_PROVIDER=openrouter
to skip NIM entirely, or VLM_PROVIDER=nvidia to disable the fallback.
Keys come from NVIDIA_API_KEY / OPENROUTER_API_KEY in the environment.

Usage:
    from nvidia_vlm import vlm_chat
    answer = vlm_chat(image_path_or_array, "Describe this image")
"""
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "qwen/qwen3.5-397b-a17b"

# name of the provider that served the most recent successful call,
# so batch scripts can record true provenance under failover
LAST_PROVIDER = None

# OpenRouter sub-providers to route around. Some hosts ignore the
# reasoning-disable flag, burn max_tokens on thinking, and return null
# content; observed 2026-07-19 on Phala and DigitalOcean. Any sub-provider
# that returns empty content gets added here at runtime.
OPENROUTER_IGNORE = {"Phala", "DigitalOcean"}

PROVIDERS = {
    "nvidia": {
        "url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "key": os.environ.get("NVIDIA_API_KEY"),
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "key": os.environ.get("OPENROUTER_API_KEY"),
    },
}


def _provider_order():
    forced = os.environ.get("VLM_PROVIDER")
    if forced:
        if forced not in PROVIDERS:
            raise ValueError(f"unknown VLM_PROVIDER {forced!r}; "
                             f"choose from {sorted(PROVIDERS)}")
        return [forced]
    return ["nvidia", "openrouter"]


def _encode_image(img_or_path, max_side=1600):
    """Accept a path, PIL Image, or numpy array. Return base64 PNG."""
    from PIL import Image
    import numpy as np
    if isinstance(img_or_path, str):
        im = Image.open(img_or_path).convert("RGB")
    elif isinstance(img_or_path, np.ndarray):
        im = Image.fromarray(img_or_path).convert("RGB")
    else:
        im = img_or_path.convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _post(payload, timeout, retries=3):
    """POST payload to each configured provider in order, with retries.

    Returns (text, provider_name). Raises RuntimeError if all fail.
    """
    errors = []
    for name in _provider_order():
        p = PROVIDERS[name]
        if not p["key"]:
            errors.append(f"{name}: no API key configured")
            continue
        for attempt in range(retries):
            body = dict(payload)
            if name == "openrouter":
                # OpenRouter runs qwen3.5 in thinking mode by default;
                # reasoning tokens count against max_tokens and NIM has
                # thinking off, so disable it to keep both providers'
                # outputs comparable.
                body["reasoning"] = {"enabled": False}
                body["provider"] = {"ignore": sorted(OPENROUTER_IGNORE)}
            req = urllib.request.Request(
                p["url"], json.dumps(body).encode(),
                {"Authorization": f"Bearer {p['key']}",
                 "Accept": "application/json",
                 "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    resp = json.load(r)
                text = resp["choices"][0]["message"]["content"]
                if text:
                    return text, name
                # empty content = the serving host ignored reasoning-disable
                # and spent the budget thinking; blacklist it and retry
                served = resp.get("provider")
                if name == "openrouter" and served:
                    OPENROUTER_IGNORE.add(served)
                errors.append(f"{name} attempt {attempt+1}: empty content "
                              f"(served by {served}, now ignored)")
                time.sleep(2 * (attempt + 1))
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                errors.append(f"{name} attempt {attempt+1}: HTTP {e.code} {detail}")
                if e.code in (400, 401, 402, 403, 404):
                    break  # not transient; move to next provider
                time.sleep(2 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                errors.append(f"{name} attempt {attempt+1}: {e}")
                time.sleep(2 * (attempt + 1))
    raise RuntimeError("all VLM providers failed:\n  " + "\n  ".join(errors))


def vlm_chat(image, question, model=DEFAULT_MODEL, max_tokens=2000,
             temperature=0, max_side=1600, timeout=120):
    """Send one image + one question to the VL endpoint.

    `image` can be a file path, PIL.Image, or numpy array.
    Returns the model's text response.
    """
    return vlm_chat_many([image], question, model=model, max_tokens=max_tokens,
                         temperature=temperature, max_side=max_side,
                         timeout=timeout)


def vlm_chat_many(images, question, model=DEFAULT_MODEL, max_tokens=2000,
                  temperature=0, max_side=1600, timeout=120):
    """Send multiple images + one question (multi-image understanding)."""
    content = [{"type": "text", "text": question}]
    for img in images:
        b64 = _encode_image(img, max_side)
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}})
    payload = {
        "model": model, "max_tokens": max_tokens, "stream": False,
        "temperature": temperature,
        "messages": [{"role": "user", "content": content}],
    }
    text, provider = _post(payload, timeout)
    global LAST_PROVIDER
    LAST_PROVIDER = provider
    if provider != "nvidia":
        print(f"[nvidia_vlm] served by fallback provider: {provider}",
              file=sys.stderr)
    return text


if __name__ == "__main__":
    # smoke test
    img_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/0125_p16.png"
    q = sys.argv[2] if len(sys.argv) > 2 else "Is this a subdivision plan? YES or NO."
    print(vlm_chat(img_path, q, max_tokens=10))
