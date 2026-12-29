import argparse
import json
from collections import Counter
from pathlib import Path

from .carcassonne_game import CarcassonneGame
from .objects.actions.meeple_action import MeepleAction
from .objects.actions.pass_action import PassAction
from .objects.actions.tile_action import TileAction
from .objects.coordinate import Coordinate
from .objects.meeple_type import MeepleType
from .replay_tiles import ReplayTiles, confirmed_spot_feature, engine_shape
from .utils.state_updater import StateUpdater


class ReplayMismatch(ValueError):
    def __init__(self, move: int, message: str):
        self.move = move
        super().__init__(f"Move {move}: {message}")


def points(frame: dict) -> dict:
    return {(tile["x"], tile["y"]): tile for tile in frame["placed"]}


def scores(frame: dict, player_ids: list[str]) -> list[int]:
    by_id = {player["id"]: player["score"] for player in frame["players"]}
    return [by_id.get(player_id) for player_id in player_ids]


def coord(state, x: int, y: int) -> Coordinate:
    return Coordinate(state.starting_position.row + y, state.starting_position.column + x)


def same_pieces(state, frame: dict, player_ids: list[str], tiles: ReplayTiles) -> bool:
    board = points(frame)
    if any((piece["x"], piece["y"]) not in board or piece["playerId"] not in player_ids for piece in frame["meeples"]):
        return False
    expected = Counter()
    observed = Counter()
    unresolved = set()
    for piece in frame["meeples"]:
        core = piece["playerId"], piece["x"], piece["y"], piece["kind"]
        if not piece.get("featureId"):
            unresolved.add(core)
        observed[core, piece.get("featureId")] += 1
    for player_id, pieces in zip(player_ids, state.placed_meeples):
        for piece in pieces:
            position = piece.coordinate_with_side
            x = position.coordinate.column - state.starting_position.column
            y = position.coordinate.row - state.starting_position.row
            farmer = piece.meeple_type == MeepleType.FARMER
            core = player_id, x, y, "field" if farmer else "standing"
            feature_id = tiles.action_feature(board[x, y], position.side, farmer)
            expected[core, feature_id] += 1
    for core in unresolved:
        expected[core, None] = sum(expected.pop(key) for key in list(expected) if key[0] == core)
        observed[core, None] = sum(observed.pop(key) for key in list(observed) if key[0] == core)
    return expected == observed


def board_groups(frames: list[dict], table_id: str) -> list[list[dict]]:
    groups = []
    previous_move = frames[0]["move"]
    previous_board = {}
    seen_ids = set()
    last_placement = None
    for frame in frames:
        move = frame["move"]
        if frame["tableId"] != table_id or not frame["supported"]:
            raise ReplayMismatch(move, "Unexpected table or unsupported rules.")
        if not previous_move <= move <= previous_move + 1:
            raise ReplayMismatch(move, f"Replay moved from {previous_move} to {move}, leaving a gap or moving backwards.")
        board = points(frame)
        if len(board) != len(frame["placed"]) or any(tile["turns"] not in range(4) for tile in board.values()):
            raise ReplayMismatch(move, "The board coordinates or tile rotations are incomplete.")
        if board != previous_board:
            added = board.keys() - previous_board.keys()
            removed = previous_board.keys() - board.keys()
            changed = {position for position in board.keys() & previous_board.keys()
                       if board[position] != previous_board[position]}
            if len(added) == 1 and not removed and not changed:
                last_placement, = added
                tile_id = board[last_placement]["id"]
                if tile_id not in range(1, 73) or tile_id in seen_ids:
                    raise ReplayMismatch(move, f"Invalid or repeated physical tile ID {tile_id}.")
                seen_ids.add(tile_id)
                groups.append([])
            elif (len(groups) > 1 and not added and not removed and changed == {last_placement}
                  and move == groups[-1][0]["move"]
                  and board[last_placement]["id"] == previous_board[last_placement]["id"]):
                # The replay can render a new tile before applying its final rotation.
                groups[-1].clear()
            else:
                raise ReplayMismatch(move, "Expected exactly one newly placed tile.")
        groups[-1].append(frame)
        previous_move, previous_board = move, board
    if points(frames[0]).get((0, 0), {}).get("id") != 36:
        raise ReplayMismatch(frames[0]["move"], "The recording must begin at the starting tile.")
    return groups


def feature_for_action(tiles: ReplayTiles, point: dict, action) -> str:
    if isinstance(action, PassAction):
        return "pass"
    return tiles.action_feature(point, action.coordinate_with_side.side, action.meeple_type == MeepleType.FARMER)


def visible_tile_squares(frame: dict, active: str, viewer: str | None) -> set[tuple[int, int]]:
    options = frame.get("tileOptions") or {}
    native = {(point["x"], point["y"]) for point in options.get("candidates", []) if "place" in point["classes"]}
    if native:
        return native if active == viewer else set()
    return {(point["x"], point["y"]) for point in options.get("highlighted", [])}


def visible_meeple_log(before: list[dict], after: list[dict], player_id: str) -> set[str]:
    existing = {event["id"] for frame in before for event in frame.get("log", []) if event["id"]}
    return {event["action"] for frame in after for event in frame.get("log", [])
            if event["id"] and event["id"] not in existing and event["kind"] == "meeple"
            and event["playerId"] == player_id and event.get("action")}


def placing_player(before: dict, after: list[dict], tile_id: int, player_ids: list[str]) -> str | None:
    recorded = {event["playerId"] for frame in after for event in frame.get("log", [])
                if event["kind"] == "tile" and (event.get("tile") or {}).get("id") == tile_id
                and event["playerId"] in player_ids}
    if len(recorded) > 1:
        raise ReplayMismatch(after[0]["move"], f"The placement log names multiple players for tile {tile_id}.")
    if recorded:
        return recorded.pop()
    if before["phase"] == "tile" and (before.get("drawnTile") or {}).get("id") in {None, tile_id}:
        return before.get("activePlayer")
    return None


def verify_discard_events(state, frames: list[dict], tiles: ReplayTiles, seen: set[int], stats: Counter) -> None:
    for frame in frames:
        for event in frame.get("log", []):
            tile_id = (event.get("tile") or {}).get("id")
            if event["kind"] != "discard" or tile_id is None or tile_id in seen:
                continue
            seen.add(tile_id)
            probe = state.simple_copy()
            probe.next_tile = tiles.base_tile(tile_id)
            game = CarcassonneGame(seed=0)
            game.state = probe
            if game.get_possible_actions() != [PassAction()]:
                raise ReplayMismatch(frame["move"], f"BGA discarded tile {tile_id}, but the engine could place it.")
            stats["identified_discards"] += 1


def verify_turn(game, before: list[dict], after: list[dict], is_last: bool, tiles: ReplayTiles,
                player_ids: list[str], stats: Counter, final_scores: list[int] | None = None,
                unresolved_spots: list[dict] | None = None, viewer: str | None = None) -> None:
    placement = after[0]
    move = placement["move"]
    board = points(placement)
    position, = board.keys() - points(before[-1]).keys()
    point = board[position]
    reference_tile = tiles.tiles[point["id"], point["turns"]]
    state = game.state
    active = player_ids[game.get_current_player()]
    observed_player = placing_player(before[-1], after, point["id"], player_ids)
    if observed_player is not None and observed_player != active:
        raise ReplayMismatch(move, f"BGA player {observed_player} placed tile {point['id']}, but the engine expected {active}.")
    # This check injects played tiles. Opponent hands are often hidden in the replay.
    state.next_tile = tiles.base_tile(point["id"])
    other_player = 1 - game.get_current_player()
    state.held_tiles[other_player] = None if is_last else state.next_tile
    state.deck = []
    possible = game.get_possible_actions()
    expected_coord = coord(state, *position)
    played = next((action for action in possible if isinstance(action, TileAction)
                   and action.coordinate == expected_coord and engine_shape(action.tile) == engine_shape(reference_tile)), None)
    if played is None:
        raise ReplayMismatch(move, f"BGA placed tile {point['id']} at {position}, rotation {point['turns']}, and the engine rejected it.")
    preview = next((frame for frame in reversed(before) if visible_tile_squares(frame, active, viewer)
                    and ((frame.get("drawnTile") or {}).get("id") == point["id"] or
                         frame["tileOptions"]["status"] == "observed" and not frame.get("drawnTile"))), None)
    if preview:
        observed = visible_tile_squares(preview, active, viewer)
        legal = {(action.coordinate.column - state.starting_position.column,
                  action.coordinate.row - state.starting_position.row) for action in possible if isinstance(action, TileAction)}
        if legal != observed:
            raise ReplayMismatch(preview["move"], f"Native highlighted squares differ. BGA only: {sorted(observed - legal)}. Engine only: {sorted(legal - observed)}.")
        stats["tile_highlight_sets"] += 1
        for candidate in preview["tileOptions"].get("candidates", []):
            native_turns = candidate.get("allowedTurns", [])
            if not native_turns:
                continue
            square = candidate["x"], candidate["y"]
            matching = {engine_shape(action.tile) for action in possible if isinstance(action, TileAction)
                        and action.coordinate == coord(state, *square)}
            rotations = {turn for turn in range(4) if engine_shape(tiles.tiles[point["id"], turn]) in matching}
            if rotations != set(native_turns):
                raise ReplayMismatch(preview["move"], f"Rotations differ at {square}. BGA: {sorted(native_turns)}. Engine: {sorted(rotations)}.")
            stats["squares_with_rotation_evidence"] += 1

    game.step(game.get_current_player(), played)
    options = game.get_possible_actions()
    by_feature = {}
    for action in options:
        by_feature.setdefault(feature_for_action(tiles, point, action), action)

    pending = next((frame for frame in after if frame.get("meepleOptions")
                    and frame["meepleOptions"]["status"] == "observed"), None)
    if pending:
        spots = [spot for spot in pending["meepleOptions"]["spots"] if spot["tileId"] == point["id"]]
        legal_features = set(by_feature) - {"pass"}
        confirmed = {spot["id"]: confirmed_spot_feature(spot) for spot in spots}
        unexpected = {feature for feature in confirmed.values() if feature is not None} - legal_features
        if unexpected:
            raise ReplayMismatch(pending["move"], f"BGA highlighted {sorted(unexpected)}, but the engine did not allow it.")
        mapped = {spot["id"]: confirmed[spot["id"]] or spot.get("featureId") for spot in spots}
        shown = set(mapped.values())
        if spots and None not in shown and len(shown) == len(spots) and shown == legal_features:
            stats["meeple_highlight_sets"] += 1
        else:
            stats["unresolved_highlight_sets"] += 1
            if unresolved_spots is not None:
                unresolved_spots.append({"move": pending["move"], "tile": point["id"],
                                         "marks": mapped,
                                         "engine": sorted(legal_features)})

    # Later frames show the settled meeple position after BGA's placement animation.
    observed_by_id = {piece["id"]: piece for frame in after for piece in frame["meeples"]
                      if (piece["x"], piece["y"]) == position}
    observed_pieces = list(observed_by_id.values())
    if any(piece["playerId"] is not None and piece["playerId"] != active for piece in observed_pieces):
        raise ReplayMismatch(move, f"Recorded meeple owner differs from the engine's active player {active}.")
    known_features = {piece["featureId"] for piece in observed_pieces if piece.get("featureId")}
    if len(known_features) > 1:
        raise ReplayMismatch(move, "The recorder found conflicting meeple positions on the newly placed tile.")
    if known_features and not known_features.issubset(by_feature):
        raise ReplayMismatch(move, f"BGA played meeple feature {next(iter(known_features))}, and the engine rejected it.")
    options_to_check = known_features or (set(by_feature) - {"pass"} if observed_pieces else set(by_feature))
    logged = visible_meeple_log(before, after, active)
    if not known_features and len(logged) == 1:
        kind = next(iter(logged))
        if kind == "pass":
            options_to_check &= {"pass"}
        else:
            options_to_check -= {"pass"}
            prefix = {"field": "f", "city": "c", "road": "r", "monastery": "m"}.get(kind)
            if prefix:
                options_to_check = {feature for feature in options_to_check if feature.startswith(prefix)}
    expected_scores = final_scores if is_last and final_scores is not None else scores(after[-1], player_ids)
    before_end = None
    if is_last:
        for frame in after:
            if frame["phase"] in {"scoring", "final"}:
                break
            if (frame["move"] > placement["move"] and frame["pile"] == 0
                    and all(player["count"] == 0 for player in frame["players"])):
                before_end = frame
    matches = []
    for feature in sorted(options_to_check):
        result = StateUpdater.apply_action(game.state, by_feature[feature])
        if result.scores != expected_scores or (not is_last and not same_pieces(result, after[-1], player_ids, tiles)):
            continue
        if before_end is not None:
            unscored = game.state.simple_copy()
            unscored.held_tiles[other_player] = played.tile
            unscored = StateUpdater.apply_action(unscored, by_feature[feature])
            if unscored.scores != scores(before_end, player_ids) or not same_pieces(unscored, before_end, player_ids, tiles):
                continue
        matches.append(result)
    if not matches:
        raise ReplayMismatch(after[-1]["move"], f"No legal meeple choice reproduced BGA's scores {expected_scores} and the recorded pieces.")
    # Equivalent unseen last-turn choices can have different pieces but the same verified score.
    game.state = matches[0]
    stats["turns"] += 1
    category = "recorded_meeples" if known_features else "logged_meeple_or_pass" if len(logged) == 1 else "inferred_meeple_or_pass"
    stats[category] += 1
    if before_end is not None:
        stats["before_final_scoring"] += 1
    if len(matches) > 1:
        stats["ambiguous_choices"] += 1


def attempt(frames: list[dict], groups: list[list[dict]], player_ids: list[str], first_player: int,
            tiles: ReplayTiles, final_scores: list[int] | None, viewer: str | None) -> dict:
    game = CarcassonneGame(seed=0)
    game.state.first_player = game.state.current_player = first_player
    stats = Counter()
    discards = set()
    unresolved_spots = []
    complete = final_scores is not None
    for index in range(1, len(groups)):
        last_board = index == len(groups) - 1
        if last_board and not complete:
            break
        verify_discard_events(game.state, groups[index - 1], tiles, discards, stats)
        verify_turn(game, groups[index - 1], groups[index], last_board, tiles, player_ids, stats,
                    final_scores, unresolved_spots, viewer)
    if complete:
        verify_discard_events(game.state, groups[-1], tiles, discards, stats)
        stats["discard_tiles_without_id"] = max(0, 72 - len(points(frames[-1])) - len(discards))
    result = {
        "status": "verified" if complete else "incomplete",
        "first_player": player_ids[first_player],
        "final_scores": dict(zip(player_ids, game.state.scores)) if complete else None,
        "coverage": dict(stats),
    }
    if unresolved_spots:
        result["unresolved_highlight_details"] = unresolved_spots
    return result


def infer_viewer(groups: list[list[dict]], player_ids: list[str]) -> str | None:
    # BGA only offers the replay perspective's player a native Pass button.
    viewers = set()
    for before, after in zip(groups, groups[1:]):
        if any((frame.get("meepleOptions") or {}).get("pass") for frame in after):
            board = points(after[0])
            position, = board.keys() - points(before[-1]).keys()
            player = placing_player(before[-1], after, board[position]["id"], player_ids)
            if player in player_ids:
                viewers.add(player)
    return next(iter(viewers)) if len(viewers) == 1 else None


def settled_scores(recording: dict, player_ids: list[str], final_snapshot: dict | None) -> list[int] | None:
    terminal = recording["frames"][-1]
    if final_snapshot is None:
        if terminal["pile"] == 0 and terminal["phase"] != "scoring" and (
            recording["status"] == "complete" or recording["status"] == "stopped" and terminal["phase"] == "final"
        ):
            return scores(terminal, player_ids)
        if (recording["status"] in {"complete", "incomplete"} and not recording.get("error")
                and (terminal.get("progress") == 100 or recording["status"] == "complete")
                and terminal["pile"] == 0 and terminal["phase"] == "scoring"
                and all(player.get("count") == 0 for player in terminal["players"])
                and "meeples" in terminal and all(piece["kind"] == "field" for piece in terminal["meeples"])):
            # The recorder timed out waiting for BGA to clear its scoring marker.
            # The verifier still checks these observed totals against engine scoring.
            return scores(terminal, player_ids)
        return None
    snapshot_board = final_snapshot["board"]
    snapshot_scores = scores({"players": snapshot_board["featureState"]["players"]}, player_ids)
    if (terminal["pile"] != 0 or final_snapshot["tableId"] != recording["tableId"]
            or final_snapshot["diagnostics"]["move"] != terminal["move"]
            or points(snapshot_board) != points(terminal)):
        raise ValueError("The final scoreboard snapshot must match the recording's table, last move, and board.")
    if any(type(score) is not int or score < recorded for score, recorded in zip(snapshot_scores, scores(terminal, player_ids))):
        raise ValueError("The final scoreboard snapshot has missing scores or scores below the recording's last frame.")
    return snapshot_scores


def verify(recording: dict, final_snapshot: dict | None = None) -> dict:
    if recording.get("version") != 1 or not recording.get("frames"):
        raise ValueError("Expected a version 1 Carcassonne Replay Recorder export.")
    frames = recording["frames"]
    groups = board_groups(frames, recording["tableId"])
    if len(groups) < 2:
        raise ValueError("The capture contains no played turns.")
    player_ids = [player["id"] for player in frames[0]["players"]]
    if len(player_ids) != 2 or len(set(player_ids)) != 2 or scores(frames[0], player_ids) != [0, 0] or frames[0]["meeples"]:
        raise ValueError("The capture must start at 0–0 with two players and no meeples on the board.")
    tiles = ReplayTiles(recording["tileCatalog"])
    first_board = points(groups[0][-1])
    next_board = points(groups[1][0])
    first_position, = next_board.keys() - first_board.keys()
    first = placing_player(groups[0][-1], groups[1], next_board[first_position]["id"], player_ids)
    final_scores = settled_scores(recording, player_ids, final_snapshot)
    viewer = recording.get("viewerId") or infer_viewer(groups, player_ids)
    candidates = [player_ids.index(first)] if first in player_ids else [0, 1]
    failures = []
    for candidate in candidates:
        try:
            result = attempt(frames, groups, player_ids, candidate, tiles, final_scores, viewer)
            if final_snapshot is not None:
                result["final_score_source"] = "separate BGA scoreboard snapshot"
            elif final_scores is not None and recording["status"] == "incomplete":
                result["final_score_source"] = "recorded BGA scoreboard at 100% replay progress"
            return result
        except ReplayMismatch as failure:
            failures.append(failure)
    raise max(failures, key=lambda failure: failure.move)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a BGA Carcassonne replay recording against the local rules engine.")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--final-snapshot", type=Path, help="Settled BGA scoreboard snapshot from the same replay.")
    args = parser.parse_args()
    try:
        final_snapshot = json.loads(args.final_snapshot.read_text(encoding="utf-8-sig")) if args.final_snapshot else None
        result = verify(json.loads(args.recording.read_text(encoding="utf-8-sig")), final_snapshot)
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        print(f"Verification failed: {error}")
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
