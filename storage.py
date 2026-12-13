import os
import re
import time
import uuid

import requests


def _get(name, default=""):
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def config():
    url = _get("SUPABASE_URL").rstrip("/")
    key = _get("SUPABASE_KEY")
    bucket = _get("SUPABASE_BUCKET", "audio-uploads") or "audio-uploads"
    return url, key, bucket


def enabled():
    url, key, _ = config()
    return bool(url and key)


def _headers(key, both):
    h = {"apikey": key}
    if both:
        h["Authorization"] = "Bearer " + key
    return h


def _call(method, path, json=None, data=None, content_type=None, timeout=30):
    url, key, _ = config()
    last = None
    for both in (False, True):
        h = _headers(key, both)
        if content_type:
            h["Content-Type"] = content_type
        r = requests.request(method, url + "/storage/v1" + path, headers=h, json=json, data=data, timeout=timeout)
        if r.status_code not in (401, 403):
            return r
        last = r
    return last


def _safe_name(name):
    stem, ext = os.path.splitext(name or "audio")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:40] or "audio"
    ext = re.sub(r"[^A-Za-z0-9.]", "", ext)[:8]
    return stem + ext


def upload(data: bytes, filename: str, expires=3600):
    _, _, bucket = config()
    path = "%s/%s_%s" % (time.strftime("%Y-%m-%d"), uuid.uuid4().hex[:10], _safe_name(filename))
    r = _call("POST", "/object/%s/%s" % (bucket, path), data=data, content_type="application/octet-stream")
    if r.status_code >= 300:
        raise RuntimeError("upload failed (%s): %s" % (r.status_code, r.text[:200]))
    s = _call("POST", "/object/sign/%s/%s" % (bucket, path), json={"expiresIn": int(expires)})
    if s.status_code >= 300:
        raise RuntimeError("could not make a signed URL (%s): %s" % (s.status_code, s.text[:200]))
    signed = s.json().get("signedURL") or s.json().get("signedUrl")
    url = config()[0] + "/storage/v1" + signed if signed.startswith("/") else signed
    return dict(path="%s/%s" % (bucket, path), url=url)


def fetch(url: str, timeout=60) -> bytes:
    r = requests.get(url, timeout=timeout)
    if r.status_code >= 300:
        raise RuntimeError("download failed (%s)" % r.status_code)
    return r.content
