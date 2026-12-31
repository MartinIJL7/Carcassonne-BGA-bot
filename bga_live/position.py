"""Translate visible BGA positions into the engine's observation and actions."""

from collections import Counter

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.carcassonne_game_state import CarcassonneGameState, optional_tile_to_json
from carcassonne.objects.actions.pass_action import PassAction
from carcassonne.objects.actions.tile_action import TileAction
from carcassonne.objects.coordinate_with_side import CoordinateWithSide
from carcassonne.objects.game_phase import GamePhase
from carcassonne.objects.meeple_position import MeeplePosition
from carcassonne.objects.meeple_type import MeepleType
from carcassonne.replay_tiles import ReplayTiles, confirmed_spot_feature, engine_shape
from carcassonne.tile_inventory import TOTAL_TILES, TileInventory
from carcassonne.utils.action_util import ActionUtil
from carcassonne.utils.tile_fitter import TileFitter
from carcassonne.verify_replay import coord, feature_for_action


def integer(value, low: int, high: int, label: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"BGA did not report a valid {label}.")
    return value


def compare(label: str, expected, actual) -> None:
    if expected != actual:
        raise ValueError(f"{label}. Engine expected {expected}, BGA showed {actual}.")


def visible_piece_feature(piece: dict) -> str | None:
    if piece["kind"] == "standing":
        confirmed = confirmed_spot_feature({"id": piece.get("spotId"), "tileId": piece["tileId"]})
        if confirmed:
            return confirmed
    return piece.get("featureId")


class LivePosition:
    def __init__(self, frame: dict, tiles: ReplayTiles, first_player: str):
        self.frame = frame
        self.tiles = tiles
        self.phase = frame["phase"]
        if not frame["supported"] or self.phase not in ("tile", "meeple", "final"):
            raise ValueError("A settled two-player base-game position with farmers is required.")
        players = sorted(frame["players"], key=lambda player: player["id"])
        self.ids = [player["id"] for player in players]
        self.viewer = frame["viewerId"]
        self.active = frame["activePlayer"]
        if (len(set(self.ids)) != 2 or len(players) != 2 or self.viewer not in self.ids
                or first_player not in self.ids or (self.phase != "final" and self.active not in self.ids)):
            raise ValueError("BGA seats, active player, or starting player could not be identified.")
        self.hands = [integer(player["count"], 0, 1, "hand count") for player in players]
        self.pile = integer(frame["pile"], 0, TOTAL_TILES - 1, "pile count")
        self.state = state = CarcassonneGame(seed=0).state
        state.first_player = self.ids.index(first_player)
        state.current_player = self.ids.index(self.active) if self.active in self.ids else state.first_player
        state.phase = GamePhase.MEEPLES if self.phase == "meeple" else GamePhase.TILES
        state.deck = []
        state.held_tiles = [None, None]
        state.scores = [integer(player["score"], 0, 1000, "score") for player in players]
        state.meeples = [integer(player["reserve"], 0, 7, "meeple reserve") for player in players]

        self.by_id = {}
        self.board = {}
        radius = state.starting_position.row
        for point in frame["placed"]:
            tile_id = integer(point["id"], 1, TOTAL_TILES, "tile ID")
            turns = integer(point["turns"], 0, 3, "tile rotation")
            square = tuple(integer(point[axis], -radius, radius, "board coordinate") for axis in ("x", "y"))
            if tile_id in self.by_id or square in self.board:
                raise ValueError("BGA reported a duplicate board tile or square.")
            self.by_id[tile_id] = self.board[square] = point
            position = coord(state, *square)
            state.board[position.row][position.column] = tiles.tiles[tile_id, turns]
        if self.board.get((0, 0), {}).get("id") != 36:
            raise ValueError("The base-game starting tile is missing from the origin.")
        self._check_board()

        self.last = self.by_id.get(frame.get("lastTileId"))
        if self.last and self.last["id"] != 36:
            tile = tiles.tiles[self.last["id"], self.last["turns"]]
            state.last_tile_action = TileAction(tile, coord(state, self.last["x"], self.last["y"]), tile.turns)
        if self.phase == "meeple" and (state.last_tile_action is None or self.hands[state.current_player] != 0):
            raise ValueError("BGA's last tile or meeple phase could not be confirmed.")

        self.known_hands = {}
        for player_id, tile_id in ((self.viewer, frame.get("heldTileId")),
                                   (self.active, frame.get("activeTileId") if self.phase == "tile" else None)):
            if tile_id is None:
                continue
            integer(tile_id, 1, TOTAL_TILES, "held tile ID")
            old = self.known_hands.get(player_id, tile_id)
            if old != tile_id or tile_id in self.by_id or not self.hands[self.ids.index(player_id)]:
                raise ValueError("BGA's visible hands disagree with the board or hand counts.")
            self.known_hands[player_id] = tile_id
        if len(set(self.known_hands.values())) != len(self.known_hands):
            raise ValueError("BGA showed the same physical tile in both hands.")
        if self.phase == "tile" and not self.hands[state.current_player]:
            raise ValueError("BGA's active player has an empty hand.")

        self.discards = {integer(tile_id, 1, TOTAL_TILES, "discarded tile ID") for tile_id in frame["discardedIds"]}
        if self.discards & (self.by_id.keys() | set(self.known_hands.values())):
            raise ValueError("BGA reports a discarded tile on the board or in hand.")
        state.discarded_tiles = [tiles.base_tile(tile_id).description for tile_id in sorted(self.discards)]
        for player_id, tile_id in self.known_hands.items():
            state.held_tiles[self.ids.index(player_id)] = tiles.base_tile(tile_id)
        observation = self.observation()
        if self.active != self.viewer and self.active in self.known_hands:
            observation["opponent_tile"] = optional_tile_to_json(state.next_tile)
        self.inventory = TileInventory(observation, (tiles.base_tile(tile_id).description for tile_id in self.by_id))

        seen = set()
        for piece in frame["meeples"]:
            point = self.by_id.get(piece["tileId"])
            if (point is None or piece["playerId"] not in self.ids or piece["kind"] not in ("standing", "field")
                    or not piece["id"] or piece["id"] in seen or piece.get("special")
                    or (piece["x"], piece["y"]) != (point["x"], point["y"])):
                raise ValueError(f"Could not identify BGA meeple {piece['id']}.")
            seen.add(piece["id"])
            farmer = piece["kind"] == "field"
            features = [feature["id"] for feature in tiles.features[point["id"], point["turns"]]
                        if (feature["kind"] == "field") == farmer]
            feature_id = visible_piece_feature(piece)
            if feature_id not in features:
                if len(features) != 1:
                    raise ValueError(f"Could not map BGA meeple {piece['id']} to a feature.")
                feature_id = features[0]
            position = CoordinateWithSide(coord(state, point["x"], point["y"]), tiles.feature_side(point, feature_id))
            state.placed_meeples[self.ids.index(piece["playerId"])].append(
                MeeplePosition(MeepleType.FARMER if farmer else MeepleType.NORMAL, position))
        if self.phase == "final":
            compare("Final hand and pile counts", [0, 0, 0], [*self.hands, self.pile])
        else:
            compare("Meeple inventory", [7, 7], [reserve + len(pieces) for reserve, pieces
                                                in zip(state.meeples, state.placed_meeples)])

    def _check_board(self):
        state = self.state
        frontier = [(0, 0)]
        visited = {(0, 0)}
        for x, y in frontier:
            neighbors = [(x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y)]
            adjoining = []
            for square in neighbors:
                point = self.board.get(square)
                adjoining.append(self.tiles.tiles[point["id"], point["turns"]] if point else None)
                if point and square not in visited:
                    visited.add(square)
                    frontier.append(square)
            position = coord(state, x, y)
            if any(adjoining) and not TileFitter.fits(state.get_tile(position.row, position.column), *adjoining, game_state=state):
                raise ValueError(f"BGA has incompatible tile edges at ({x}, {y}).")
        if visited != self.board.keys():
            raise ValueError("BGA's board has disconnected tiles.")

    def observation(self) -> dict:
        observation = self.state.observation(self.ids.index(self.viewer))
        return {**observation, "hand_sizes": self.hands, "pile_size": self.pile}

    def legal_tile(self, point: dict) -> TileAction:
        tile_id = point["id"]
        reference = self.tiles.tiles[tile_id, point["turns"]]
        probe = self.state.simple_copy()
        probe.next_tile = self.tiles.base_tile(tile_id)
        location = coord(probe, point["x"], point["y"])
        for action in ActionUtil.get_possible_actions(probe):
            if isinstance(action, TileAction) and action.coordinate == location and engine_shape(action.tile) == engine_shape(reference):
                # Preserve the physical orientation's canonical feature coordinates.
                return TileAction(reference, location, reference.turns)
        raise ValueError(f"BGA placed tile {tile_id} at ({point['x']}, {point['y']}) with an illegal rotation.")

    def moves(self) -> dict:
        if self.active != self.viewer or self.phase == "final":
            raise ValueError("BGA is not showing a decision for your seat.")
        if self.phase == "tile":
            return self._tile_moves()
        return self._meeple_moves()

    def _tile_moves(self) -> dict:
        tile_id = self.known_hands.get(self.viewer)
        if not tile_id:
            raise ValueError("BGA's held tile could not be read. Use the modern tile art.")
        options = self.frame["tileOptions"]
        native = {(point["x"], point["y"]): point.get("allowedTurns", []) for point in options}
        actions = ActionUtil.get_possible_actions(self.state)
        legal = {}
        for action in actions:
            if isinstance(action, TileAction):
                origin = self.state.starting_position
                square = (action.coordinate.column - origin.column, action.coordinate.row - origin.row)
                legal.setdefault(square, set()).add(engine_shape(action.tile))
        if set(legal) != set(native):
            raise ValueError(f"Legal tile squares differ. BGA only: {sorted(native.keys() - legal.keys())}. "
                             f"Engine only: {sorted(legal.keys() - native.keys())}.")
        shapes = [engine_shape(self.tiles.tiles[tile_id, turns]) for turns in range(4)]
        for square, turns in native.items():
            if turns and legal[square] != {shapes[turn] for turn in turns}:
                engine_turns = [turn * 90 for turn, shape in enumerate(shapes) if shape in legal[square]]
                raise ValueError(f"Legal rotations at {square}. Engine expected {engine_turns}°, "
                                 f"BGA showed {[turn * 90 for turn in turns]}°.")
        moves = {}
        for action in actions:
            if isinstance(action, PassAction):
                moves[action] = {"kind": "wait"}
                continue
            origin = self.state.starting_position
            x, y = action.coordinate.column - origin.column, action.coordinate.row - origin.row
            turns = [turn for turn in (native[x, y] or range(4)) if shapes[turn] == engine_shape(action.tile)]
            moves[action] = {"kind": "tile", "tileId": tile_id, "x": x, "y": y, "turns": turns}
        return moves

    def _meeple_moves(self) -> dict:
        options = self.frame["meepleOptions"]
        if not options["pass"] or options.get("confirm"):
            raise ValueError("BGA is not offering a fresh meeple choice with Pass.")
        by_feature = {}
        for spot in options["spots"]:
            if (spot["tileId"], spot["x"], spot["y"]) != (self.last["id"], self.last["x"], self.last["y"]):
                raise ValueError(f"BGA offered a meeple spot on another tile: {spot['id']}.")
            feature = confirmed_spot_feature(spot) or spot.get("featureId")
            if not feature:
                raise ValueError(f"Could not map BGA meeple spot {spot['id']} to a feature.")
            by_feature.setdefault(feature, []).append(spot["id"])
        actions = ActionUtil.get_possible_actions(self.state)
        features = {action: feature_for_action(self.tiles, self.last, action) for action in actions}
        expected = set(features.values()) - {"pass"}
        compare("Legal meeple features", sorted(expected), sorted(by_feature))
        return {
            action: {"kind": "pass"} if feature == "pass" else {
                "kind": "meeple", "spotId": min(by_feature[feature]), "tileId": self.last["id"], "featureId": feature
            } for action, feature in features.items()
        }


def compare_pieces(expected: CarcassonneGameState, observed: LivePosition) -> None:
    for seat, player_id in enumerate(observed.ids):
        # A standing meeple may be stored on either port of the same road or city.
        points = observed.board
        def features(pieces):
            for piece in pieces:
                position = piece.coordinate_with_side
                origin = expected.starting_position
                square = (position.coordinate.column - origin.column, position.coordinate.row - origin.row)
                point = points[square]
                feature = observed.tiles.action_feature(point, position.side, piece.meeple_type == MeepleType.FARMER)
                yield point["id"], feature
        compare(f"Meeples on board for player {player_id}",
                sorted(Counter(features(expected.placed_meeples[seat])).elements()),
                sorted(Counter(features(observed.state.placed_meeples[seat])).elements()))
