import json
import unittest
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from random import Random
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.objects.actions.pass_action import PassAction
from carcassonne.objects.game_phase import GamePhase
from carcassonne.objects.meeple_type import MeepleType
from carcassonne.replay_tiles import ReplayTiles, engine_shape
from training.search import MonteCarloSearch

from .__main__ import Bridge, make_server
from .position import LivePosition
from .verification import verify_transition

CATALOG = json.loads((Path(__file__).parent / "test_catalog.json").read_text(encoding="utf-8"))
TILES = ReplayTiles(CATALOG)


def scoring_turn():
    """Recreate the visible geometry and counters from the recorded four-point turn."""
    players = [{"id": "1", "score": 0, "count": 1, "reserve": 7},
               {"id": "2", "score": 0, "count": 1, "reserve": 7}]
    start = {"id": 36, "x": 0, "y": 0, "turns": 0}
    curve = {"id": 48, "x": 1, "y": 0, "turns": 0}
    cap = {"id": 17, "x": 0, "y": -1, "turns": 3}
    first = {"tableId": "123", "viewerId": "1", "activePlayer": "1", "phase": "tile",
             "placed": [start, curve], "lastTileId": 48, "players": players, "pile": 68,
             "heldTileId": 17, "activeTileId": 17, "meeples": [], "discardedIds": [], "log": [], "supported": True,
             "tileOptions": [{"x": x, "y": y} for x, y in ((0, -1), (0, 1), (1, -1), (2, 0))]}
    second = deepcopy(first)
    second.update(phase="meeple", placed=[start, curve, cap], lastTileId=17, heldTileId=None, activeTileId=None)
    second["players"][0]["count"] = 0
    second["meepleOptions"] = {"pass": True, "spots": [
        {"id": f"partspot_17_{slot}", "tileId": 17, "x": 0, "y": -1, "featureId": feature}
        for slot, feature in enumerate(("c0", "c1", "f0"), start=1)
    ]}
    final = deepcopy(second)
    final.update(phase="tile", pile=67, heldTileId=37, activeTileId=27, activePlayer="2")
    final["players"][0].update(score=4, count=1)
    final["log"] = [{"id": "log_6", "kind": "meeple", "playerId": "1", "action": "city", "tile": None}]
    return first, second, final


def position(frame):
    return LivePosition(frame, TILES, "2")


class LiveTest(unittest.TestCase):
    def test_scoring_turn_matches_board_reserve_draw_and_turn(self):
        tile, meeple, after = map(position, scoring_turn())
        chosen = next(move for move in tile.moves().values()
                      if (move["x"], move["y"]) == (0, -1) and 3 in move["turns"])
        self.assertEqual(verify_transition(tile, meeple, chosen)["message"], "Tile placement verified")
        city = next(move for move in meeple.moves().values() if move.get("featureId") == "c1")
        self.assertEqual(verify_transition(meeple, after, city)["scores"], {"1": 4, "2": 0})

    def test_rejects_mismatched_native_options_and_scores(self):
        tile, meeple, after = scoring_turn()
        tile["tileOptions"].pop()
        with self.assertRaisesRegex(ValueError, "Legal tile squares differ"):
            position(tile).moves()
        bad_spot = deepcopy(meeple)
        bad_spot["meepleOptions"]["spots"].pop()
        with self.assertRaisesRegex(ValueError, "Legal meeple features"):
            position(bad_spot).moves()
        after["players"][0]["score"] = 2
        city = next(move for move in position(meeple).moves().values() if move.get("featureId") == "c1")
        with self.assertRaisesRegex(ValueError, "Engine expected \[4, 0\], BGA showed \[2, 0\]"):
            verify_transition(position(meeple), position(after), city)

    def test_verifies_observed_opponent_action_and_a_pass(self):
        tile, _, after = scoring_turn()
        for frame in (tile, after):
            frame["viewerId"] = "2"
        tile["heldTileId"] = 27
        after["heldTileId"] = 27
        self.assertEqual(verify_transition(position(tile), position(after))["message"], "Turn verified (c1)")
        after["players"][0]["score"] = 0
        after["log"][0]["action"] = "pass"
        self.assertEqual(verify_transition(position(tile), position(after))["message"], "Turn verified (pass)")

    def test_requires_parity_when_bga_skips_our_meeple_phase(self):
        tile, _, after = scoring_turn()
        after["log"][0]["action"] = "pass"
        after["players"][0]["score"] = 0
        move = next(move for move in position(tile).moves().values()
                    if (move["x"], move["y"]) == (0, -1) and 3 in move["turns"])
        with self.assertRaisesRegex(ValueError, "skipped the meeple phase"):
            verify_transition(position(tile), position(after), move)

    def test_verifies_final_scoring_and_winner(self):
        game = CarcassonneGame(seed=7)
        rng = Random(17)
        while game.state.phase != GamePhase.MEEPLES or game.state.deck or any(game.state.held_tiles):
            self.assertFalse(game.is_finished(), "The fixture must end after a placed tile.")
            game.step(game.get_current_player(), rng.choice(game.get_possible_actions()))
        state = game.state
        ids = ["1", "2"]
        active = state.current_player
        origin = state.starting_position
        available = defaultdict(list)
        for tile_id in range(72, 0, -1):
            if tile_id != 36:
                available[TILES.base_tile(tile_id).description].append(tile_id)
        board = {}
        for row, tiles in enumerate(state.board):
            for column, tile in enumerate(tiles):
                if tile is None:
                    continue
                x, y = column - origin.column, row - origin.row
                tile_id = available[tile.description].pop() if x or y else 36
                turns = next(turn for turn in range(4) if engine_shape(TILES.tiles[tile_id, turn]) == engine_shape(tile))
                board[row, column] = {"id": tile_id, "x": x, "y": y, "turns": turns}
        last = state.last_tile_action.coordinate
        pieces = []
        for seat, meeples in enumerate(state.placed_meeples):
            for piece in meeples:
                target = piece.coordinate_with_side
                row, column = target.coordinate.row, target.coordinate.column
                point = board[row, column]
                tile = state.board[row][column]
                farmer = piece.meeple_type == MeepleType.FARMER
                if farmer:
                    farm = next(farm for farm in tile.farms if farm.farmer_positions[0] == target.side)
                    feature = next(feature["id"] for feature in TILES.features[point["id"], point["turns"]]
                                   if feature["kind"] == "field" and
                                   set(feature["ports"]) == {(port + 7) % 8 for port in farm.tile_connections})
                else:
                    feature = TILES.action_feature(point, target.side, False)
                pieces.append({"id": str(len(pieces)), "tileId": point["id"], "x": point["x"], "y": point["y"],
                               "playerId": ids[seat], "kind": "field" if farmer else "standing", "featureId": feature})
        before = {"tableId": "123", "viewerId": ids[active], "activePlayer": ids[active], "phase": "meeple",
                  "placed": list(board.values()), "lastTileId": board[last.row, last.column]["id"],
                  "players": [{"id": ids[i], "score": state.scores[i], "count": 0, "reserve": state.meeples[i]} for i in range(2)],
                  "pile": 0, "meeples": pieces, "discardedIds": [], "log": [], "supported": True}
        game.step(active, PassAction())
        after = deepcopy(before)
        after.update(phase="final", activePlayer=None, meeples=[])
        for index, player in enumerate(after["players"]):
            player.update(score=game.state.scores[index], reserve=game.state.meeples[index])
        initial = LivePosition(before, TILES, "1")
        final = LivePosition(after, TILES, "1")
        result = verify_transition(initial, final, {"kind": "pass"})
        self.assertEqual(result["winnerId"], ids[game.get_winner()])
        self.assertEqual(list(result["scores"].values()), game.state.scores)

    def test_rejects_bad_native_rotation_and_reports_no_turn_for_other_seat(self):
        tile, _, _ = scoring_turn()
        tile["tileOptions"][0]["allowedTurns"] = [0]
        with self.assertRaisesRegex(ValueError, "Legal rotations"):
            position(tile).moves()
        tile.update(viewerId="2", heldTileId=27)
        with self.assertRaisesRegex(ValueError, "your seat"):
            position(tile).moves()

    def test_loopback_endpoints(self):
        bridge = Bridge(MonteCarloSearch(), Random(7))
        with make_server(bridge, 0) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                root = "http://127.0.0.1:" + str(server.server_port)
                tile, _, _ = scoring_turn()
                body = json.dumps({"tileCatalog": CATALOG, "firstPlayerId": "2", "frame": tile, "decisionKey": "test-key"})
                headers = {"Content-Type": "application/json", "X-Carcassonne-Live": "1",
                           "Origin": "chrome-extension://" + "a" * 32}
                with urlopen(Request(root + "/decision", body.encode(), headers), timeout=10) as response:
                    decision = json.load(response)
                self.assertEqual(decision["decisionKey"], "test-key")
                self.assertEqual(decision["move"]["tileId"], 17)
                headers["Origin"] = "https://boardgamearena.com"
                with self.assertRaises(HTTPError) as forbidden:
                    urlopen(Request(root + "/decision", body.encode(), headers), timeout=5)
                self.assertEqual(forbidden.exception.code, 403)
                forbidden.exception.close()
            finally:
                server.shutdown()
                worker.join()
