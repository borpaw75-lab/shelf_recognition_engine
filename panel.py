"""Lokalny przegląd zdjęć z input/ z możliwością cofnięcia usunięcia."""
import argparse
import errno
import hashlib
import io
import json
import os
import threading
import webbrowser
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

from prepare_source import PHOTO_EXTENSIONS

ASSETS = Path(__file__).with_name("panel")
PANEL_ID = hashlib.sha256(os.fsencode(ASSETS.resolve())).hexdigest()
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/panel.css": ("panel.css", "text/css"), "/panel.js": ("panel.js", "text/javascript")}


class Gallery:
    def __init__(self, folder):
        self.folder = folder
        self.trash = folder / ".kosz"
        self.lock = threading.Lock()
        folder.mkdir(exist_ok=True)
        self.paths = {}

    def check_dirs(self):
        if self.folder.is_symlink() or self.trash.is_symlink():
            raise ValueError("Katalog zdjęć i kosz nie mogą być dowiązaniami symbolicznymi.")

    @staticmethod
    def describe(path):
        stat = path.lstat()
        key = (path.parent.name, path.name, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        return dict(id=hashlib.sha256(repr(key).encode()).hexdigest(), name=path.name, size=stat.st_size)

    def listing(self):
        with self.lock:
            self.check_dirs()
            result = {"photos": [], "trash": []}
            paths = {}
            for group, folder in (("photos", self.folder), ("trash", self.trash)):
                if not folder.exists():
                    continue
                for path in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
                    if (path.name.startswith(".") or path.suffix.lower() not in PHOTO_EXTENSIONS
                            or path.is_symlink() or not path.is_file()):
                        continue
                    item = self.describe(path)
                    result[group].append(item)
                    paths[item["id"]] = path
            self.paths = paths
            return result

    def lookup(self, key):
        self.check_dirs()
        path = self.paths.get(key)
        if (path is None or path.is_symlink() or not path.is_file()
                or self.describe(path)["id"] != key):
            raise FileNotFoundError("Zdjęcie zmieniło się. Odśwież listę.")
        return path

    def move(self, key, restore):
        with self.lock:
            path = self.lookup(key)
            if (path.parent == self.trash) != restore:
                raise ValueError("Zdjęcie nie znajduje się w wybranym katalogu.")
            if not restore:
                self.trash.mkdir(exist_ok=True)
            dest = (self.folder if restore else self.trash) / path.name
            # link() nigdy nie zastępuje istniejącego pliku, nawet przy kolizji nazw.
            os.link(path, dest, follow_symlinks=False)
            path.unlink()
            del self.paths[key]
            item = self.describe(dest)
            self.paths[item["id"]] = dest
            return item

    def picture(self, key, small):
        with self.lock:
            path = self.lookup(key)
            stream = path.open("rb")
        with stream, Image.open(stream) as image:
            if not small and image.format in ("JPEG", "PNG", "WEBP"):
                stream.seek(0)
                return Image.MIME[image.format], stream.read()
            if small:
                image.thumbnail((240, 240))
            preview = ImageOps.exif_transpose(image).convert("RGB")
            out = io.BytesIO()
            preview.save(out, "JPEG", quality=83 if small else 95)
            return "image/jpeg", out.getvalue()


class PanelHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data, mime="application/json", cache=False):
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("X-Shelf-Panel", PANEL_ID)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host:
            return self.reply(403, {"error": "Niedozwolony host."})
        gallery = self.server.gallery
        route, _, key = self.path.rpartition("/")
        if self.command == "POST":
            if self.headers.get("Origin") != "http://" + host or self.headers.get("X-Panel") != "1":
                return self.reply(403, {"error": "Otwórz panel przez lokalny adres."})
            if route in ("/api/remove", "/api/restore"):
                return self.reply(200, gallery.move(key, route == "/api/restore"))
        elif self.path in FILES:
            name, mime = FILES[self.path]
            return self.reply(200, (ASSETS / name).read_bytes(), mime)
        elif self.path == "/api/list":
            return self.reply(200, gallery.listing())
        elif route in ("/photo", "/thumb"):
            mime, data = gallery.picture(key, route == "/thumb")
            return self.reply(200, data, mime, cache=True)
        self.reply(404, {"error": "Nieznany adres."})

    def do_GET(self):
        try:
            self.handle_request()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except FileNotFoundError:
            self.reply(404, {"error": "Nie znaleziono pliku. Odśwież listę."})
        except FileExistsError:
            self.reply(409, {"error": "Plik o tej nazwie już istnieje. Nie nadpisano go."})
        except (ValueError, Image.DecompressionBombError) as exc:
            self.reply(400, {"error": str(exc)})
        except OSError:
            self.reply(500, {"error": "Nie udało się odczytać lub przenieść pliku."})

    do_POST = do_GET


def make_server(folder, port):
    gallery = Gallery(folder)
    gallery.check_dirs()
    server = ThreadingHTTPServer(("127.0.0.1", port), PanelHandler)
    server.gallery = gallery
    return server


def panel_running(port):
    """Rozpoznaj panel projektu, również uruchomiony przed dodaniem nagłówka."""
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/panel.js")
        with conn.getresponse() as response:
            if response.status != 200:
                return False
            project = response.getheader("X-Shelf-Panel")
            if project is not None:
                return project == PANEL_ID
            script = (ASSETS / "panel.js").read_bytes()
            return response.read(len(script) + 1) == script
    except (OSError, HTTPException):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="bash run.sh --panel")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Nie otwieraj przeglądarki automatycznie")
    args = parser.parse_args()
    try:
        server = make_server(Path("input"), args.port)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            parser.error(f"Nie można uruchomić panelu ({exc}).")
        if not panel_running(args.port):
            parser.error(f"Port {args.port} jest zajęty. Wybierz wolny port przez bash run.sh --panel --port 0.")
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Panel zdjęć już działa pod adresem {url}", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        return
    except (ValueError, OverflowError) as exc:
        parser.error(f"Nie można uruchomić panelu ({exc}). Sprawdź input/ i port --port.")
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Panel zdjęć  {url}    Zatrzymaj przez Ctrl+C", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
