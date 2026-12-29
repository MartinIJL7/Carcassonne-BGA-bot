import unittest
from collections import Counter

from ..carcassonne_game import CarcassonneGame
from ..carcassonne_game_state import CarcassonneGameState, action_from_json, action_to_json
from ..game_statistics import GameStatistics
from ..objects.actions.meeple_action import MeepleAction
from ..objects.actions.pass_action import PassAction
from ..objects.actions.tile_action import TileAction
from ..objects.coordinate import Coordinate
from ..objects.coordinate_with_side import CoordinateWithSide
from ..objects.meeple_position import MeeplePosition
from ..objects.meeple_type import MeepleType
from ..objects.side import Side
from ..tile_sets.base_deck import base_tile_counts, base_tiles
from ..tile_sets.supplementary_rules import SupplementaryRule
from ..utils.points_collector import PointsCollector


class TestBaseGame(unittest.TestCase):
    def test_setup_deals_the_base_deck_and_places_the_starting_tile(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        starter = state.get_tile(state.starting_position.row, state.starting_position.column)

        self.assertEqual(starter.description, "city_top_straight_road")
        self.assertEqual(len(state.deck), 69)
        tiles = [starter, *state.held_tiles, *state.deck]
        self.assertEqual(Counter(tile.description for tile in tiles), base_tile_counts)
        self.assertEqual(state.players, 2)
        self.assertEqual(state.meeples, [7, 7])
        self.assertEqual(state.abbots, [0, 0])
        self.assertEqual(state.big_meeples, [0, 0])
        self.assertEqual(state.supplementary_rules, [SupplementaryRule.FARMERS])

        action = game.get_possible_actions()[0]
        self.assertIsInstance(action, TileAction)
        game.step(0, action_from_json(action_to_json(action)))
        meeple_types = {
            choice.meeple_type for choice in game.get_possible_actions() if isinstance(choice, MeepleAction)
        }
        self.assertIn(MeepleType.FARMER, meeple_types)
        self.assertTrue(meeple_types <= {MeepleType.NORMAL, MeepleType.FARMER})

    def test_player_draws_after_finishing_their_own_turn(self):
        game = CarcassonneGame(seed=7)
        opening = game.state
        first_replacement = opening.deck[0]
        opponent_tile = opening.held_tiles[1]

        game.step(0, game.get_possible_actions()[0])
        self.assertEqual(game.get_current_player(), 0)
        self.assertEqual(game.state.held_tiles, [None, opponent_tile])
        self.assertEqual(len(game.state.deck), 69)
        game.step(0, PassAction())

        self.assertEqual(game.get_current_player(), 1)
        self.assertEqual(game.state.held_tiles, [first_replacement, opponent_tile])
        self.assertEqual(len(game.state.deck), 68)
        self.assertIsNotNone(opening.held_tiles[0])
        observation = game.get_observation(0)
        self.assertEqual(observation["held_tile"], {"description": first_replacement.description, "turns": 0})
        self.assertEqual(observation["hand_sizes"], [1, 1])
        self.assertEqual(observation["pile_size"], 68)
        self.assertNotIn("deck", observation)
        self.assertNotIn("held_tiles", observation)
        self.assertNotIn("next_tile", observation)

    def test_player_sees_opponents_tile_only_during_opponents_turn(self):
        game = CarcassonneGame(seed=7)
        first_tile, second_tile = game.state.to_json()["held_tiles"]

        self.assertIsNone(game.get_observation(0)["opponent_tile"])
        self.assertEqual(game.get_observation(1)["opponent_tile"], first_tile)
        self.assertEqual(game.get_observation(1)["held_tile"], second_tile)

        game.step(0, game.get_possible_actions()[0])
        self.assertIsNone(game.get_observation(1)["opponent_tile"])
        game.step(0, PassAction())

        self.assertIsNone(game.get_observation(1)["opponent_tile"])
        self.assertEqual(game.get_observation(0)["opponent_tile"], second_tile)
        self.assertIsNotNone(game.get_observation(0)["held_tile"])

    def test_state_round_trips_with_an_empty_hand_during_the_meeple_phase(self):
        game = CarcassonneGame(seed=7)
        game.step(0, game.get_possible_actions()[0])

        saved = game.state.to_json()
        restored = CarcassonneGameState.from_json(saved)

        self.assertIsNone(restored.held_tiles[0])
        self.assertFalse(restored.is_terminated())
        self.assertEqual(restored.to_json(), saved)

    def test_legacy_state_loads_with_the_active_tile_and_deals_the_other_hand(self):
        game = CarcassonneGame(seed=7)
        saved = game.state.to_json()
        active_tile, opponent_tile = saved.pop("held_tiles")
        saved["next_tile"] = active_tile
        saved["deck"].insert(0, opponent_tile)

        restored = CarcassonneGameState.from_json(saved)

        self.assertEqual(restored.to_json(), game.state.to_json())

    def test_unplaceable_tile_is_discarded_without_ending_the_turn(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        start = state.starting_position
        state.board[start.row][start.column] = base_tiles["chapel"]
        state.next_tile = base_tiles["full_city_with_shield"]
        opponent_tile = state.held_tiles[1]
        state.deck = [base_tiles["chapel"]]

        self.assertEqual(game.get_possible_actions(), [PassAction()])
        game.step(0, PassAction())
        self.assertEqual(game.get_current_player(), 0)
        self.assertEqual(game.state.next_tile.description, "chapel")
        self.assertIs(game.state.held_tiles[1], opponent_tile)
        self.assertEqual(len(game.state.deck), 0)
        self.assertTrue(all(isinstance(action, TileAction) for action in game.get_possible_actions()))

    def test_discard_with_empty_pile_leaves_opponents_last_turn_intact(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        start = state.starting_position
        state.board[start.row][start.column] = base_tiles["chapel"]
        state.held_tiles = [base_tiles["full_city_with_shield"], base_tiles["chapel"]]
        state.deck = []

        self.assertEqual(game.get_possible_actions(), [PassAction()])
        game.step(0, PassAction())

        self.assertEqual(game.get_current_player(), 1)
        game.step(1, game.get_possible_actions()[0])
        self.assertFalse(game.is_finished())
        game.step(1, PassAction())
        self.assertTrue(game.is_finished())

    def test_last_draw_is_played_after_the_other_players_final_tile(self):
        game = CarcassonneGame(seed=7)
        game.state.held_tiles = [base_tiles["chapel"], base_tiles["chapel"]]
        game.state.deck = [base_tiles["chapel"]]

        for player in (0, 1, 0):
            self.assertEqual(game.get_current_player(), player)
            game.step(player, game.get_possible_actions()[0])
            self.assertFalse(game.is_finished())
            game.step(player, PassAction())

        self.assertTrue(game.is_finished())

    def test_tied_owners_each_score_full_city_points(self):
        state = CarcassonneGame(seed=7).state
        start = state.starting_position
        neighbor = Coordinate(start.row - 1, start.column)
        state.board[neighbor.row][neighbor.column] = base_tiles["city_top"].turn(2)
        state.meeples = [6, 6]
        state.placed_meeples = [
            [MeeplePosition(MeepleType.NORMAL, CoordinateWithSide(start, Side.TOP))],
            [MeeplePosition(MeepleType.NORMAL, CoordinateWithSide(neighbor, Side.BOTTOM))],
        ]

        statistics = GameStatistics(state.players)
        PointsCollector.remove_meeples_and_collect_points(state, neighbor, statistics=statistics)

        self.assertEqual(state.scores, [4, 4])
        self.assertEqual([points["cities"] for points in statistics.points], [4, 4])
        self.assertEqual(state.meeples, [7, 7])

    def test_tile_east_of_monastery_completes_it(self):
        state = CarcassonneGame(seed=7).state
        monastery = state.starting_position
        last_tile = Coordinate(monastery.row, monastery.column + 1)
        for row in range(monastery.row - 1, monastery.row + 2):
            for column in range(monastery.column - 1, monastery.column + 2):
                state.board[row][column] = base_tiles["chapel"]
        state.board[monastery.row - 1][monastery.column + 2] = base_tiles["chapel"]
        state.meeples[1] = 6
        state.placed_meeples[1].append(
            MeeplePosition(MeepleType.NORMAL, CoordinateWithSide(monastery, Side.CENTER))
        )

        statistics = GameStatistics(state.players)
        PointsCollector.remove_meeples_and_collect_points(state, last_tile, statistics=statistics)

        self.assertEqual(state.scores, [0, 9])
        self.assertEqual([points["monasteries"] for points in statistics.points], [0, 9])
        self.assertEqual(state.meeples, [7, 7])

    def test_farmer_scores_a_completed_city_at_game_end(self):
        state = CarcassonneGame(seed=7).state
        start = state.starting_position
        neighbor = Coordinate(start.row - 1, start.column)
        state.board[neighbor.row][neighbor.column] = base_tiles["city_top"].turn(2)
        state.meeples[0] = 6
        state.placed_meeples[0].append(
            MeeplePosition(MeepleType.FARMER, CoordinateWithSide(start, Side.TOP_LEFT))
        )

        PointsCollector.remove_meeples_and_collect_points(state, neighbor)
        self.assertEqual(state.scores, [0, 0])
        self.assertEqual(state.meeples, [6, 7])

        PointsCollector.count_final_scores(state)
        self.assertEqual(state.scores, [3, 0])
        self.assertEqual(state.meeples, [7, 7])

    def test_starting_tile_copies_keep_fields_separate_across_the_city(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        start = state.starting_position
        neighbor = Coordinate(start.row - 1, start.column)
        starter = base_tiles["city_top_straight_road"]
        state.meeples[1] = 6
        state.placed_meeples[1].append(
            MeeplePosition(MeepleType.FARMER, CoordinateWithSide(start, Side.TOP_LEFT))
        )
        state.next_tile = starter
        state.held_tiles[1] = None
        state.deck = []

        game.step(0, TileAction(starter.turn(2), neighbor, 2))

        farmer = MeepleAction(MeepleType.FARMER, CoordinateWithSide(neighbor, Side.BOTTOM_RIGHT))
        self.assertIn(farmer, game.get_possible_actions())
        statistics = GameStatistics(state.players)
        game.step(0, farmer, statistics=statistics)

        self.assertTrue(game.is_finished())
        self.assertEqual(game.state.scores, [3, 3])
        self.assertEqual([points["fields"] for points in statistics.points], [3, 3])
        self.assertEqual(statistics.meeples_placed, [1, 0])
        self.assertEqual(statistics.remaining_meeples, (6, 6))
        self.assertEqual(game.state.meeples, [7, 7])
