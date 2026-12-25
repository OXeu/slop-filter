"""Minimal zero-dependency local HTTP server with proper application/wasm MIME type."""

from __future__ import annotations

import http.server
import socketserver
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 8765


class WasmHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".mjs": "application/javascript; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".sfm": "application/octet-stream",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)


class ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


def main() -> None:
    with ReusableTCPServer(("127.0.0.1", PORT), WasmHandler) as httpd:
        print(f"Serving SlopFilter demo at http://127.0.0.1:{PORT}/web-demo/")
        print(f"Userscript install URL: http://127.0.0.1:{PORT}/userscript/slop-filter.user.js")
        print("Press Ctrl+C to stop.")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
