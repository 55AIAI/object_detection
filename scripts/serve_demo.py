"""Local preview with explicit JavaScript module MIME types."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar


class Handler(SimpleHTTPRequestHandler):
    extensions_map: ClassVar[dict[str, str]] = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 5091), partial(Handler, directory=str(Path(__file__).resolve().parents[1] / "demo"))) as server:
        print("VisionFlow: http://127.0.0.1:5091", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
