"""Local Windows HTTP server with full HTTP Range (206) support for smooth MP4 scrubbing."""
from __future__ import annotations

import mimetypes
import os
import re
import socket
import sys
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class RangeRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        req_path = self.path.split("?", 1)[0].lower()
        if req_path.endswith((".mp4", ".bin", ".jpg", ".jpeg", ".png", ".json")):
            self.send_header("Cache-Control", "no-cache, must-revalidate")
        else:
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            index = os.path.join(path, "index.html")
            if os.path.exists(index):
                path = index
            else:
                return super().send_head()
        if not os.path.isfile(path):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        ctype = self.guess_type(path)
        f = open(path, "rb")
        fs = os.fstat(f.fileno())
        file_len = fs.st_size
        range_hdr = self.headers.get("Range")

        if range_hdr:
            m = RANGE_RE.match(range_hdr.strip())
            if m:
                start_s, end_s = m.group(1), m.group(2)
                if start_s == "" and end_s != "":
                    suffix = int(end_s)
                    start = max(0, file_len - suffix)
                    end = file_len - 1
                else:
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else file_len - 1
                end = min(end, file_len - 1)
                if start > end or start >= file_len:
                    f.close()
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_len}")
                    self.end_headers()
                    return None
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_len}")
                self.send_header("Content-Length", str(length))
                self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                self.end_headers()
                f.seek(start)
                self._range_remaining = length
                return f

        self._range_remaining = None
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(file_len))
        self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
        self.end_headers()
        return f

    def copyfile(self, source, outputfile):
        rem = getattr(self, "_range_remaining", None)
        if rem is None:
            return super().copyfile(source, outputfile)
        bufsize = 256 * 1024
        while rem > 0:
            chunk = source.read(min(bufsize, rem))
            if not chunk:
                break
            try:
                outputfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                break
            rem -= len(chunk)

    def log_message(self, format, *args):
        pass


def get_lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith("127."):
                ips.append(primary)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


def pick_port(preferred: int = 8765) -> int:
    for p in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", p))
                return p
            except OSError:
                continue
    return 0


def main():
    mimetypes.add_type("video/mp4", ".mp4")
    mimetypes.add_type("text/html; charset=utf-8", ".html")
    port = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else pick_port(8765)
    no_open = "--no-open" in sys.argv
    host = "127.0.0.1" if "--local" in sys.argv else "0.0.0.0"
    httpd = ThreadingHTTPServer((host, port), RangeRequestHandler)
    actual_port = httpd.server_address[1]
    local_url = f"http://127.0.0.1:{actual_port}/index.html"
    lan_ips = get_lan_ips() if host == "0.0.0.0" else []
    print(f"Soccer4D listening on {host}:{actual_port}", flush=True)
    print(f"  Local : {local_url}", flush=True)
    for ip in lan_ips:
        print(f"  LAN   : http://{ip}:{actual_port}/index.html", flush=True)
    if not no_open:
        try:
            webbrowser.open(f"http://{lan_ips[0]}:{actual_port}/index.html" if lan_ips else local_url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
