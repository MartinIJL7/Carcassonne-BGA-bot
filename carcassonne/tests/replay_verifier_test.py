import unittest

from ..replay_tiles import confirmed_spot_feature
from ..verify_replay import ReplayMismatch, board_groups, placing_player, settled_scores, visible_tile_squares


class TestReplayVerifier(unittest.TestCase):
    def test_confirmed_road_spot_overrides_the_geometry_on_verified_layouts(self):
        for tile_id in (9, 13, 27, 32, 37, 52):
            with self.subTest(tile_id=tile_id):
                self.assertEqual(confirmed_spot_feature({
                    "tileId": tile_id, "id": f"partspot_{tile_id}_1", "featureId": "f0",
                }), "r0")
        self.assertIsNone(confirmed_spot_feature({"tileId": 27, "id": "partspot_27_3"}))
        self.assertIsNone(confirmed_spot_feature({"tileId": 62, "id": "partspot_62_1"}))

    def test_placement_log_takes_precedence_over_a_stale_turn_label(self):
        before = {"phase": "tile", "activePlayer": "red", "drawnTile": {"id": 9}}
        after = [{"move": 4, "log": [
            {"kind": "tile", "playerId": "green", "tile": {"id": 9}},
            {"kind": "tile", "playerId": "red", "tile": {"id": 40}},
        ]}]
        self.assertEqual(placing_player(before, after, 9, ["green", "red"]), "green")

    def test_native_preview_applies_only_to_the_viewers_turn(self):
        frame = {"tileOptions": {"candidates": [
            {"x": 1, "y": 2, "classes": ["place"]},
            {"x": 3, "y": 4, "classes": []},
        ]}}
        self.assertEqual(visible_tile_squares(frame, active="green", viewer="green"), {(1, 2)})
        self.assertEqual(visible_tile_squares(frame, active="red", viewer="green"), set())

    def test_score_animation_needs_a_settled_scoreboard(self):
        players = [{"id": "green", "score": 125}, {"id": "red", "score": 110}]
        placed = [{"x": 0, "y": 0, "id": 36, "turns": 0}]
        recording = {"tableId": "sample", "status": "complete", "frames": [{
            "move": 134, "phase": "scoring", "pile": 0, "players": players, "placed": placed,
        }]}
        self.assertIsNone(settled_scores(recording, ["green", "red"], None))
        final_snapshot = {"tableId": "sample", "diagnostics": {"move": 134}, "board": {
            "placed": placed, "featureState": {"players": [
                {"id": "green", "score": 131}, {"id": "red", "score": 116},
            ]},
        }}
        self.assertEqual(settled_scores(recording, ["green", "red"], final_snapshot), [131, 116])
        final_snapshot["tableId"] = "different"
        with self.assertRaisesRegex(ValueError, "must match"):
            settled_scores(recording, ["green", "red"], final_snapshot)

    def test_only_the_just_placed_tile_can_finish_rotating_in_the_same_move(self):
        starter = {"x": 0, "y": 0, "id": 36, "turns": 0}
        new_tile = {"x": 1, "y": 0, "id": 34, "turns": 0}
        initial = {"tableId": "sample", "supported": True, "move": 1, "placed": [starter]}
        placing = {**initial, "move": 2, "placed": [starter, new_tile]}
        settled = {**placing, "placed": [starter, {**new_tile, "turns": 1}]}

        self.assertEqual(board_groups([initial, placing, settled], "sample"), [[initial], [settled]])
        with self.assertRaises(ReplayMismatch):
            board_groups([initial, placing, {**settled, "move": 3}], "sample")
        with self.assertRaises(ReplayMismatch):
            board_groups([initial, placing, {**placing, "placed": [{**starter, "turns": 1}, new_tile]}], "sample")

    def test_completed_board_can_use_captured_scores_with_a_stale_scoring_marker(self):
        frame = {"phase": "scoring", "progress": 100, "pile": 0, "players": [
            {"id": "green", "score": 79, "count": 0}, {"id": "red", "score": 92, "count": 0},
        ], "meeples": [{"kind": "field"}]}
        recording = {"status": "incomplete", "frames": [frame]}

        self.assertEqual(settled_scores(recording, ["green", "red"], None), [79, 92])
        frame["meeples"].append({"kind": "standing"})
        self.assertIsNone(settled_scores(recording, ["green", "red"], None))
