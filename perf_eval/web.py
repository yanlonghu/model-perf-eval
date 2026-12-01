"""Local-only workbench. All report and configuration downloads stay in the browser."""

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .browser_api import handle_request

STATIC = Path(__file__).resolve().parent / "static"


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, payload):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def as_json(self, status, obj):
        self.reply(
            status,
            "application/json; charset=utf-8",
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(),
        )

    def local(self):
        expected = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == expected and self.headers.get("Origin") in (
            None,
            "http://" + expected,
        )

    def do_GET(self):
        if not self.local():
            return self.as_json(403, {"error": "请使用终端显示的本机地址"})
        path = urlsplit(self.path).path
        if path in ("/api/optimizer", "/api/examples"):
            return self.as_json(200, handle_request(path))
        files = {
            "/": ("index.html", "text/html"),
            "/app.js": ("app.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        if path in files:
            filename, mime = files[path]
            return self.reply(200, mime + "; charset=utf-8", (STATIC / filename).read_bytes())
        self.as_json(404, {"error": "页面不存在"})

    def do_POST(self):
        if not self.local():
            return self.as_json(403, {"error": "请使用本机页面提交评估"})
        if self.path not in ("/api/run", "/api/compare"):
            return self.as_json(404, {"error": "地址不存在"})
        if self.headers.get_content_type() != "application/json":
            return self.as_json(415, {"error": "须提交 JSON"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1048576:
                return self.as_json(413, {"error": "单个配置须介于1字节和1 MiB之间"})
            body = self.rfile.read(length).decode("utf-8")
            return self.as_json(200, handle_request(self.path, body))
        except (ValueError, RecursionError) as exc:
            return self.as_json(400, {"error": str(exc)})


def serve(port=0, open_browser=False):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"评估面板  {url}\n按 Ctrl+C 停止。", flush=True)
        if open_browser:
            threading.Timer(0.25, webbrowser.open, args=[url]).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
