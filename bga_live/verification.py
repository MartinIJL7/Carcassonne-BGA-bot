"""Verify settled BGA changes using the engine and the draw counts BGA exposes."""

from carcassonne.carcassonne_game import winner_from_scores
from carcassonne.objects.actions.meeple_action import MeepleAction
from carcassonne.objects.actions.pass_action import PassAction
from carcassonne.objects.game_phase import GamePhase
from carcassonne.utils.action_util import ActionUtil
from carcassonne.utils.points_collector import PointsCollector
from carcassonne.utils.state_updater import StateUpdater
from carcassonne.verify_replay import feature_for_action

from .position import LivePosition, compare, compare_pieces, visible_piece_feature


def _new_log(before, after):
    seen = {event["id"] for event in before.frame["log"] if event["id"]}
    return [event for event in after.frame["log"] if event["id"] and event["id"] not in seen]


def _verify_discard(position, state, seat, tile_id):
    probe = state.simple_copy()
    probe.phase = GamePhase.TILES
    probe.current_player = seat
    probe.next_tile = position.tiles.base_tile(tile_id)
    if ActionUtil.get_possible_actions(probe) != [PassAction()]:
        raise ValueError(f"BGA discarded tile {tile_id}, but the engine found a legal square.")


def _verify_counts(before, after, state, *, placed, finished, events):
    active = before.state.current_player
    hands, pile = before.hands.copy(), before.pile
    changed = set()
    if placed:
        hands[active] = 0
        changed.add(active)
    if finished and pile:
        hands[active] = 1
        pile -= 1
        changed.add(active)
    next_seat = 1 - active if finished else active
    if not hands[next_seat] and hands[1 - next_seat]:
        next_seat = 1 - next_seat
    discarded = after.inventory.discard_count - before.inventory.discard_count
    known = after.discards - before.discards
    if discarded < 0 or len(known) > discarded:
        raise ValueError("The change in BGA's discard count disagrees with the visible tile inventory.")
    if placed and after.phase == "meeple" and discarded:
        raise ValueError("BGA showed a discard during a pending meeple decision.")
    for event in events:
        if event["kind"] == "discard" and (event.get("tile") or {}).get("id") in known:
            compare("Discarding player", before.ids[next_seat], event["playerId"])
    for tile_id in known:
        _verify_discard(before, state, next_seat, tile_id)
    for _ in range(discarded):
        if not hands[next_seat]:
            raise ValueError("BGA reported a discard without a tile in hand.")
        changed.add(next_seat)
        hands[next_seat] = int(pile > 0)
        pile -= hands[next_seat]
        if not hands[next_seat] and hands[1 - next_seat]:
            next_seat = 1 - next_seat
    compare("Tiles in the pile", pile, after.pile)
    compare("Hand counts", hands, after.hands)
    if any(hands) or after.phase == "meeple":
        compare("Active player", before.ids[active if after.phase == "meeple" else next_seat], after.active)
    else:
        compare("Game phase", "final", after.phase)
    for seat, player_id in enumerate(before.ids):
        if seat not in changed and player_id in before.known_hands and player_id in after.known_hands:
            compare(f"Held tile for player {player_id}", before.known_hands[player_id], after.known_hands[player_id])


def _finish(before, after, state, last, command, events, spotted, auto_pass):
    options = {}
    for action in ActionUtil.get_possible_actions(state):
        options.setdefault(feature_for_action(before.tiles, last, action), action)
    if command and command["kind"] in ("pass", "meeple"):
        expected = "pass" if command["kind"] == "pass" else command["featureId"]
        if expected not in options:
            raise ValueError(f"The engine did not allow the submitted meeple choice {expected}.")
        allowed = {expected}
    elif auto_pass:
        compare("BGA skipped the meeple phase, but the engine's options differ", ["pass"], sorted(options))
        allowed = {"pass"}
    else:
        allowed = set(options)

    kinds = {event["action"] for event in events
             if event["kind"] == "meeple" and event["playerId"] == before.active and event["action"]}
    if len(kinds) > 1:
        raise ValueError("Multiple meeple decisions appeared before the position settled.")
    if kinds:
        kind = next(iter(kinds))
        prefix = {"field": "f", "city": "c", "road": "r", "monastery": "m"}.get(kind)
        logged = ({"pass"} if kind == "pass" else
                  {feature for feature in options if feature.startswith(prefix) and feature != "pass"} if prefix else
                  set(options) - {"pass"})
        allowed &= logged
    observed_features = {feature for piece in [*spotted, *after.frame["meeples"]]
                         if piece["tileId"] == last["id"] and piece["playerId"] == before.active
                         and (feature := visible_piece_feature(piece))}
    if observed_features:
        allowed &= observed_features
    if not allowed:
        raise ValueError("The visible meeple placement disagrees with the engine or the submitted choice.")
    matched, mismatches = [], []
    for feature in sorted(allowed):
        candidate = state.simple_copy()
        action = options[feature]
        if isinstance(action, MeepleAction):
            StateUpdater.play_meeple(candidate, action)
        StateUpdater.remove_meeples_and_update_score(candidate)
        if after.phase == "final":
            PointsCollector.count_final_scores(candidate)
        try:
            compare("Scores after turn", candidate.scores, after.state.scores)
            # BGA can keep final-scored pieces displayed as part of the final board.
            if after.phase != "final":
                compare("Meeples in reserve", candidate.meeples, after.state.meeples)
                compare_pieces(candidate, after)
        except ValueError as error:
            mismatches.append(f"{feature}: {error}")
        else:
            matched.append(feature)
    if len(matched) != 1:
        if not matched:
            raise ValueError("No matching meeple decision. " + " ".join(mismatches))
        raise ValueError(f"BGA's meeple decision is ambiguous among {', '.join(matched)}.")
    return matched[0]


def verify_transition(before: LivePosition, after: LivePosition, command: dict | None = None, spotted=()) -> dict:
    if (before.frame["tableId"], before.ids, before.viewer) != (after.frame["tableId"], after.ids, after.viewer):
        raise ValueError("The table or seats changed during the decision.")
    if before.phase == "final":
        raise ValueError("The previous position was already final.")
    if any(after.board.get(square) != point for square, point in before.board.items()):
        raise ValueError("A previously confirmed BGA tile moved, rotated, or disappeared.")
    added = after.board.keys() - before.board.keys()
    events = _new_log(before, after)
    state = before.state
    last = before.last
    if before.phase == "tile" and len(added) == 1:
        last = after.board[next(iter(added))]
        expected_hand = before.known_hands.get(before.active)
        if expected_hand is not None:
            compare("Placed physical tile ID", expected_hand, last["id"])
        if command:
            compare("Submitted tile and square", (command["tileId"], command["x"], command["y"]),
                    (last["id"], last["x"], last["y"]))
            if last["turns"] not in command["turns"]:
                raise ValueError(f"Tile rotation differs. Expected {command['turns']}, BGA showed {last['turns']}.")
        owners = {event["playerId"] for event in events if event["kind"] == "tile"
                  and (event.get("tile") or {}).get("id") == last["id"] and event["playerId"]}
        if owners:
            compare("Tile placement actor", {before.active}, owners)
        state = StateUpdater.apply_action(state, before.legal_tile(last))
    elif (before.phase == "tile" and not added and after.phase in ("tile", "final")
          and after.inventory.discard_count > before.inventory.discard_count and not command):
        held = before.known_hands.get(before.active)
        if held is not None:
            _verify_discard(before, state, state.current_player, held)
        _verify_counts(before, after, state, placed=False, finished=False, events=events)
        expected = state.simple_copy()
        if after.phase == "final":
            PointsCollector.count_final_scores(expected)
        compare("Scores after discard", expected.scores, after.state.scores)
        if after.phase != "final":
            compare("Meeples in reserve", expected.meeples, after.state.meeples)
            compare_pieces(expected, after)
        return _result(after, "Discard verified")
    elif before.phase != "meeple" or added or after.phase == "meeple":
        raise ValueError("BGA advanced through an unobserved board change. Review the table before resuming.")

    finished = after.phase != "meeple"
    _verify_counts(before, after, state, placed=bool(added), finished=finished, events=events)
    if not finished:
        compare("Tile awaiting meeple choice", last, after.last)
        compare("Scores before meeple choice", state.scores, after.state.scores)
        compare("Meeples before placement", state.meeples, after.state.meeples)
        compare_pieces(state, after)
        return _result(after, "Tile placement verified")
    feature = _finish(before, after, state, last, command, events, spotted,
                      auto_pass=bool(command and command["kind"] == "tile"))
    return _result(after, f"Turn verified ({feature})")


def _result(after, message):
    result = {"message": message, "scores": dict(zip(after.ids, after.state.scores))}
    if after.phase == "final":
        winner = winner_from_scores(after.state.scores, first_player=after.state.first_player)
        result["winnerId"] = after.ids[winner]
    return result
