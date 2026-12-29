import unittest
from unittest.mock import patch

from ..board_analysis import PositionAnalysis, analyze_position
from ..carcassonne_game import CarcassonneGame
from ..carcassonne_game_state import CarcassonneGameState
from ..objects.actions.meeple_action import MeepleAction
from ..objects.actions.pass_action import PassAction
from ..objects.actions.tile_action import TileAction
from ..objects.coordinate import Coordinate
from ..objects.coordinate_with_side import CoordinateWithSide
from ..objects.meeple_position import MeeplePosition
from ..objects.meeple_type import MeepleType
from ..objects.side import Side
from ..tile_sets.base_deck import base_tile_counts, base_tiles
from ..utils.tile_position_finder import TilePositionFinder


class TestBoardAnalysis(unittest.TestCase):
    def test_inventory_and_draw_odds_with_a_hidden_hand_and_unknown_discard(self):
        game = CarcassonneGame(seed=7)
        observation = game.get_observation(0)
        analysis = analyze_position(observation)
        inventory = analysis.inventory
        self.assertEqual((inventory.board_count, inventory.pile_size, inventory.remaining_count), (1, 69, 71))
        self.assertEqual(inventory.hidden_in_hand, 1)
        self.assertEqual(inventory.by_type["city_top_straight_road"].not_placed, 3)
        name = "chapel"
        copies = base_tile_counts[name] - int(observation["held_tile"]["description"] == name)
        available = inventory.by_type[name].availability
        self.assertEqual(available.unseen, (copies, copies))
        self.assertAlmostEqual(available.next_draw[0], copies / 70)
        self.assertAlmostEqual(inventory.availability((name,), draws=2).future_draws[0],
                               1 - (70 - copies) * (69 - copies) / (70 * 69))

        observation["pile_size"] -= 1
        observation["discarded_tiles"] = [None]
        after = analyze_position(observation).inventory
        self.assertEqual(after.unknown_discards, 1)
        self.assertEqual(after.by_type[name].availability.unseen, (copies - 1, copies))
        self.assertEqual(after.availability(base_tile_counts.keys()).remaining, (70, 70))
        observation["discarded_tiles"] = [name]
        after = analyze_position(observation).inventory
        self.assertEqual(after.by_type[name].not_placed, base_tile_counts[name])
        self.assertEqual(after.by_type[name].availability.unseen, (copies - 1, copies - 1))

    def test_forced_discard_is_visible_and_history_round_trips(self):
        game = CarcassonneGame(seed=7)
        prior = game.state
        start = prior.starting_position
        prior.board[start.row][start.column] = base_tiles["chapel"]
        prior.next_tile = base_tiles["full_city_with_shield"]
        prior.deck = [base_tiles["chapel"]]
        self.assertEqual(game.get_possible_actions(), [PassAction()])
        game.step(0, PassAction())
        self.assertEqual(prior.discarded_tiles, [])
        for player in (0, 1):
            observation = game.get_observation(player)
            self.assertEqual(observation["discarded_tiles"], ["full_city_with_shield"])
            inventory = analyze_position(observation).inventory
            self.assertEqual(inventory.by_type["full_city_with_shield"].availability.remaining, (0, 0))
            self.assertEqual(inventory.availability(base_tile_counts.keys()).next_draw, (0, 0))
        saved = game.state.to_json()
        self.assertEqual(CarcassonneGameState.from_json(saved).to_json(), saved)

    def test_square_rotation_catalog_agrees_with_engine_for_every_type(self):
        game = CarcassonneGame(seed=7)
        player = game.get_current_player()
        game.step(player, game.get_possible_actions()[0])
        game.step(player, PassAction())
        analysis = analyze_position(game.get_observation(game.get_current_player()))
        for name, tile in base_tiles.items():
            if name not in base_tile_counts:
                continue
            moves = [(move.coordinate.row, move.coordinate.column, move.turns)
                     for move in TilePositionFinder.possible_playing_positions(game.state, tile)]
            self.assertEqual(moves, sorted(moves), name)
            actual = {(row, column, turn) for (row, column), fit in analysis.fits.items()
                      for turn in fit.rotations.get(name, ())}
            self.assertEqual(actual, set(moves), name)
        square = next(fit for fit in analysis.fits.values() if fit.matches)
        expected = sum(analysis.inventory.by_type[name].availability.remaining[0] for name in square.matches)
        self.assertEqual(square.availability.remaining, (expected, expected))

    def test_preview_fits_fields_and_meeple_scores_match_real_play(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        starter = state.starting_position
        above = Coordinate(starter.row - 1, starter.column)
        tile = base_tiles["city_top_straight_road"]
        state.next_tile = tile
        state.held_tiles[1] = None
        state.deck = []
        state.scores = [4, 7]
        state.meeples[1] = 6
        state.placed_meeples[1].append(
            MeeplePosition(MeepleType.FARMER, CoordinateWithSide(starter, Side.TOP_LEFT))
        )
        observation = game.get_observation(0)
        analysis = analyze_position(observation)
        before = game.state.to_json()
        placement = TileAction(tile.turn(2), above, 2)
        preview = analysis.preview(placement)
        self.assertEqual(analysis.projected_scores, (4, 7))
        self.assertEqual(preview.projected_scores, (4, 10))
        self.assertTrue(any(not field.claimed for field in preview.fields))
        claimed = next(field for field in preview.fields if field.claimed)
        self.assertEqual((claimed.farmers, claimed.completed_cities, claimed.unfinished_cities, claimed.points),
                         ((0, 1), 1, 0, 3))
        farmer = MeepleAction(MeepleType.FARMER, CoordinateWithSide(above, Side.BOTTOM_RIGHT))
        self.assertEqual(preview.meeple_projections[farmer], (7, 10))
        after_farmer = preview.after_meeple(farmer)
        productive = [field.controllers for field in after_farmer.fields if field.points]
        self.assertCountEqual(productive, [(0,), (1,)])
        self.assertEqual(game.state.to_json(), before)

        game.step(0, placement)
        actual = analyze_position(game.get_observation(0))
        self.assertEqual(preview.inventory.by_type, actual.inventory.by_type)
        for square, expected in actual.fits.items():
            fit = preview.fit_at(square)
            self.assertEqual(fit.rotations, expected.rotations)
            self.assertEqual(fit.availability, expected.availability)
        self.assertIsNone(preview.fit_at((above.row, above.column)))
        self.assertEqual({key: value.rotations for key, value in preview.fits.items()},
                         {key: value.rotations for key, value in actual.fits.items()})
        self.assertEqual(preview.fields, actual.fields)
        game.step(0, farmer)
        self.assertEqual(tuple(game.state.scores), after_farmer.projected_scores)
        self.assertEqual(analyze_position(game.get_observation(0)).projected_scores, after_farmer.projected_scores)

    def test_tied_field_awards_full_points_and_counts_a_city_once(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        row, column = state.starting_position.row, state.starting_position.column
        state.board[row][column] = base_tiles["city_top"]
        state.board[row - 1][column] = base_tiles["city_top"].turn(2)
        state.board[row][column + 1] = state.board[row - 1][column + 1] = base_tiles["chapel"]
        state.held_tiles = [None, None]
        state.deck = []
        for player, offset in enumerate((0, -1)):
            state.placed_meeples[player] = [MeeplePosition(
                MeepleType.FARMER, CoordinateWithSide(Coordinate(row + offset, column + 1), Side.TOP_LEFT)
            )]
        with patch.object(PositionAnalysis, "_rotations_at", side_effect=AssertionError("Unexpected tile-fit lookup")):
            analysis = analyze_position(game.get_observation(0))
            self.assertEqual(analysis.projected_scores, (3, 3))
        field = next(field for field in analysis.fields if field.claimed)
        self.assertEqual(field.farmers, (1, 1))
        self.assertEqual(field.controllers, (0, 1))
        self.assertEqual(field.completed_cities, 1)
        self.assertEqual(field.awarded_points, (3, 3))
