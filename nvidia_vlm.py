#!/usr/bin/env python3
"""nvidia_vlm.py - adapter for NVIDIA NIM VL endpoints.

Wraps the NVIDIA integrate API as a drop-in replacement for the local
llama.cpp server, so vlm_read.py and the corpus batch scripts can use
the 397B Qwen on NVIDIA's endpoint instead of the 7B on workstation-lewis.

Usage:
    from nvidia_vlm import vlm_chat
    answer = vlm_chat(image_path_or_array, "Describe this image")
"""
import base64
import io
import json
import os
import urllib.request

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_KEY = os.environ.get(
    "NVIDIA_API_KEY",
    "REDACTED-REVOKED-NVAPI-KEY")
DEFAULT_MODEL = "qwen/qwen3.5-397b-a17b"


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


def vlm_chat(image, question, model=DEFAULT_MODEL, max_tokens=2000,
             temperature=0, max_side=1600, timeout=120):
    """Send one image + one question to the NVIDIA VL endpoint.

    `image` can be a file path, PIL.Image, or numpy array.
    Returns the model's text response.
    """
    b64 = _encode_image(image, max_side)
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": False,
        "temperature": temperature,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
    }
    req = urllib.request.Request(
        NVIDIA_URL, json.dumps(payload).encode(),
        {"Authorization": f"Bearer {NVIDIA_KEY}",
         "Accept": "application/json",
         "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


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
    req = urllib.request.Request(
        NVIDIA_URL, json.dumps(payload).encode(),
        {"Authorization": f"Bearer {NVIDIA_KEY}",
         "Accept": "application/json",
         "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


if __name__ == "__main__":
    # smoke test
    import sys
    img_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/0125_p16.png"
    q = sys.argv[2] if len(sys.argv) > 2 else "Is this a subdivision plan? YES or NO."
    print(vlm_chat(img_path, q, max_tokens=10))
