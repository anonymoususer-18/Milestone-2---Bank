#!/usr/bin/env python3
"""Upload bank policy documents to Azure Blob Storage THROUGH document-service (via the gateway, as ADMIN),
then optionally trigger ingestion. Standard library only.

    python scripts/upload_docs.py                     # uploads the 5 core documents in sample-docs/
    python scripts/upload_docs.py --ingest            # ... and runs POST /ai/ingest
    python scripts/upload_docs.py sample-docs/demo/fixed-deposit-scheme-2026.pdf --ingest   # demo step 13
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from smoke_test import load_env  # noqa: E402


def request(method, url, data=None, headers=None, timeout=600):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def multipart(path: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def main() -> int:
    env = load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="files to upload (default: the 5 core documents)")
    ap.add_argument("--base-url", default=f"http://localhost:{env.get('GATEWAY_PORT', '8088')}")
    ap.add_argument("--ingest", action="store_true")
    args = ap.parse_args()

    st, body = request("POST", f"{args.base_url}/auth/login",
                       json.dumps({"username": env.get("ADMIN_USERNAME", "admin"),
                                   "password": env["ADMIN_PASSWORD"]}).encode(),
                       {"Content-Type": "application/json"})
    if st != 200:
        print("admin login failed:", body)
        return 1
    auth = {"Authorization": f"Bearer {body['access_token']}"}

    files = [Path(f) for f in args.files] or sorted(p for p in (ROOT / "sample-docs").iterdir()
                                                    if p.suffix in (".pdf", ".docx", ".txt"))
    for f in files:
        data, ctype = multipart(f)
        st, body = request("POST", f"{args.base_url}/documents", data, {**auth, "Content-Type": ctype})
        print(f"upload {f.name:40} -> {st} {body.get('blob_path') if st == 201 else body}")

    st, body = request("GET", f"{args.base_url}/documents", headers=auth)
    print(f"\nBlob container '{body.get('container')}' now holds {body.get('count')} documents:")
    for d in body.get("documents", []):
        print(f"  - {d['name']:40} {d['size_bytes']:>7} bytes  uploaded {d.get('uploaded_at')}")

    if args.ingest:
        st, body = request("POST", f"{args.base_url}/ai/ingest", b"{}", {**auth, "Content-Type": "application/json"})
        print(f"\ningestion -> {st}")
        print(json.dumps(body, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
