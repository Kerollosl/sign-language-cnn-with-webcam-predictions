"""Open this project's demo in your browser.

    python demo.py                 start the demo
    python demo.py --pack FOLDER   copy it for a host that refuses model files

Needs only Python 3.9 or newer. Files too big to keep in git are listed in web/downloads.json
and fetched once. Every project in the set uses this same file.
"""

import argparse
import base64
import functools
import hashlib
import http.server
import io
import json
import shutil
import tarfile
import threading
import urllib.request
import webbrowser
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
REFUSED = {".onnx", ".task", ".bin"}  # the page looks for these again with .txt added


def download_missing():
    """Fetch each file in web/downloads.json that is not there yet, and check it."""
    listed = WEB / "downloads.json"
    for item in json.loads(listed.read_text()) if listed.exists() else []:
        # Either one file ("to") or some members of a .tgz ("unpack": {member: file}).
        files = item.get("unpack") or {None: item["to"]}
        if all((WEB / file).exists() for file in files.values()):
            continue
        print("Downloading", item["url"].rsplit("/", 1)[-1])
        with urllib.request.urlopen(item["url"]) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise SystemExit(f"{item['url']} does not match its checksum.")
        archive = tarfile.open(fileobj=io.BytesIO(data)) if "unpack" in item else None
        for member, file in files.items():
            target = WEB / file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read() if archive else data)


def pack(folder):
    """Copy web/, with refused file types stored as base64 text."""
    if folder.exists():
        raise SystemExit(f"{folder} already exists.")
    shutil.copytree(WEB, folder, ignore=shutil.ignore_patterns("downloads.json"))
    for file in [f for f in folder.rglob("*") if f.suffix in REFUSED]:
        file.with_name(file.name + ".txt").write_bytes(base64.b64encode(file.read_bytes()))
        file.unlink()
    print("Packed into", folder)


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
    }

    def log_message(self, *args):
        pass


def serve(port, browser):
    handler = functools.partial(Handler, directory=str(WEB))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        url = f"http://localhost:{port}"
        print(f"Demo running at {url} (Ctrl+C to stop)")
        if browser:
            threading.Timer(0.5, webbrowser.open, [url]).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description="Open the demo in your browser.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    parser.add_argument("--pack", type=Path, metavar="FOLDER", help="copy the demo for a host that refuses model files")
    args = parser.parse_args()
    download_missing()
    if args.pack:
        pack(args.pack)
    else:
        serve(args.port, not args.no_browser)


if __name__ == "__main__":
    main()
