"""Run the iteration-200 BGA bridge on the loopback interface."""

import argparse
import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from random import Random

from carcassonne.replay_tiles import ReplayTiles
from training.search import MonteCarloSearch, SearchConfig

from .position import LivePosition
from .verification import verify_transition

HOST = "127.0.0.1"
PORT = 8765
DEFAULT_RUN = Path(__file__).resolve().parents[1] / "runs" / "quality-7-8games-12sims"
EXTENSION_ORIGIN = re.compile(r"chrome-extension://[a-p]{32}")
MAX_REQUEST = 256_000


@lru_cache(maxsize=2)
def _tiles(catalog: str) -> ReplayTiles:
    return ReplayTiles(json.loads(catalog))


class Bridge:
    def __init__(self, search: MonteCarloSearch, rng: Random):
        self.search = search
        self.rng = rng

    def handle(self, route: str, data: dict) -> dict:
        tiles = _tiles(json.dumps(data["tileCatalog"], sort_keys=True))
        first = data["firstPlayerId"]
        position = LivePosition(data["frame"], tiles, first)
        if route == "/verify":
            before = LivePosition(data["before"], tiles, first)
            return verify_transition(before, position, data.get("command"), data.get("spotted", []))
        moves = position.moves()
        if len(moves) == 1:
            move = next(iter(moves.values()))
        else:
            result = self.search.search(position.observation(), list(moves), self.rng)
            visits = max(result.visits.values())
            move = moves[self.rng.choice([action for action in moves if result.visits[action] == visits])]
        return {"decisionKey": data["decisionKey"], "move": move, "engineActions": len(moves)}


def make_server(bridge: Bridge, port: int = PORT) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(8)
            super().setup()

        def do_POST(self):
            origin = self.headers.get("Origin")
            host = f"{HOST}:{self.server.server_port}"
            if (self.headers.get("Host") != host or self.headers.get("X-Carcassonne-Live") != "1"
                    or (origin is not None and not EXTENSION_ORIGIN.fullmatch(origin))):
                self.reply(403, {"error": "Only the local Carcassonne extension can call this bridge."})
                return
            if self.path not in ("/decision", "/verify"):
                self.reply(404, {"error": "Unknown bridge endpoint."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_REQUEST or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a bounded JSON request.")
                payload = json.loads(self.rfile.read(size))
                self.reply(200, bridge.handle(self.path, payload))
            except ValueError as error:
                self.reply(422, {"error": str(error)})
            except (TypeError, KeyError, AttributeError, IndexError, StopIteration, TimeoutError):
                self.reply(400, {"error": "The bridge received an incomplete BGA position."})
            except (BrokenPipeError, ConnectionResetError):
                return

        def reply(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return HTTPServer((HOST, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--iteration", type=int, default=200)
    args = parser.parse_args()
    checkpoint = args.run_dir / f"iteration-{args.iteration:06d}" / "model.keras"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint unavailable: {checkpoint}")
    config = SearchConfig(**json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))["search"])
    from training.device import configure_device
    from training.model import PolicyValueModel

    configure_device("cpu", threads=3)
    model = PolicyValueModel.load(checkpoint)
    with make_server(Bridge(MonteCarloSearch(config, model), Random())) as server:
        print(f"BGA bridge ready at http://{HOST}:{PORT} using {checkpoint.name} from {checkpoint.parent.name}.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
