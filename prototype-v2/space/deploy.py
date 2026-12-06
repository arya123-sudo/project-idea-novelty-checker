#!/usr/bin/env python3
"""Deploy helper for the v2 ZeroGPU Gradio Space. Local tooling only (not uploaded).
Uses the registered custom.huggingface credential via dynamic_credentials."""
import base64
import json
import sys
import urllib.request
import urllib.error
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request

BASE = "https://huggingface.co"
SPACE = "Aryayaliga1212/novelty-checker-v2"
HERE = Path(__file__).resolve().parent


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused")


def call(method, path, body=None, raw=None, content_type="application/json"):
    data = raw
    if body is not None:
        data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", content_type)
    add_surrogate_to_request(req, "custom.huggingface", allowed_hosts=["huggingface.co"])
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=120) as resp:
            out = resp.read().decode(errors="replace")
            print(f"OK {resp.status}: {out[:800]}")
            return 0
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode(errors='replace')[:800]}", file=sys.stderr)
        return 1


def create():
    return call("POST", "/api/repos/create",
                {"type": "space", "name": "novelty-checker-v2", "sdk": "gradio", "private": False})


def hardware():
    return call("POST", f"/api/spaces/{SPACE}/hardware", {"hardware": "zero"})


def runtime():
    return call("GET", f"/api/spaces/{SPACE}/runtime")


def upload():
    files = ["app.py", "engine.py", "aspects.py", "sources.py", "requirements.txt",
             "README.md", "data/ideas_dataset.csv"]
    lines = [{"key": "header", "value": {"summary": "Novelty Checker v2 hybrid engine (Gradio)"}}]
    for rel in files:
        content = base64.b64encode((HERE / rel).read_bytes()).decode()
        lines.append({"key": "file", "value": {"path": rel, "content": content, "encoding": "base64"}})
    raw = "\n".join(json.dumps(x) for x in lines).encode()
    return call("POST", f"/api/spaces/{SPACE}/commit/main", raw=raw,
                content_type="application/x-ndjson")


if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.exit({"create": create, "hardware": hardware, "runtime": runtime, "upload": upload}[cmd]())
