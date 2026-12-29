from collections import Counter
from random import Random
import unittest

from carcassonne.carcassonne_game import CarcassonneGame, winner_from_scores
from carcassonne.carcassonne_game_state import CarcassonneGameState
from carcassonne.objects.actions.pass_action import PassAction
from carcassonne.objects.game_phase import GamePhase
from carcassonne.tile_sets.base_deck import base_tile_counts, base_tiles
from carcassonne.utils.state_updater import StateUpdater

from .search import MonteCarloSearch, SearchConfig, WorldSampler, _terminal_value


class TestMonteCarloSearch(unittest.TestCase):
    def test_sample_preserves_visible_state_and_tile_inventory(self):
        game = CarcassonneGame(seed=7)
        view = game.get_observation(0)
        sampler = WorldSampler(view)
        first = sampler.sample(Random(1))
        second = sampler.sample(Random(2))
        for world in (first, second):
            self.assertEqual(world.observation(0), view)
            placed = (tile for row in world.board for tile in row if tile is not None)
            self.assertEqual(Counter(tile.description for tile in (*placed, *world.held_tiles, *world.deck)),
                             base_tile_counts)
            self.assertEqual(len(world.deck), 69)
        self.assertNotEqual(first.deck, second.deck)

    def test_hidden_opponent_hand_and_deck_order_do_not_affect_search(self):
        game = CarcassonneGame(seed=7)
        search = MonteCarloSearch(SearchConfig(simulations=4, max_depth=4))
        actions = game.get_possible_actions()
        snapshot = game.state.to_json()
        first = search.search(game.get_observation(0), actions, Random(4), explore=True)
        self.assertEqual(game.state.to_json(), snapshot)
        self.assertEqual(set(first.policy), set(actions))
        self.assertEqual(sum(first.visits.values()), 4)
        self.assertAlmostEqual(sum(first.policy.values()), 1)

        game.state.held_tiles[1], game.state.deck[0] = game.state.deck[0], game.state.held_tiles[1]
        game.state.deck.reverse()
        second = search.search(game.get_observation(0), game.get_possible_actions(), Random(4), explore=True)
        self.assertEqual(first, second)

    def test_forced_discard_and_simulated_replacement(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        start = state.starting_position
        state.board[start.row][start.column] = base_tiles["chapel"]
        state.held_tiles = [base_tiles["full_city_with_shield"], None]
        state.deck = [base_tiles["chapel"]]
        discarded = Counter(base_tile_counts)
        discarded.subtract(["chapel", "chapel", "full_city_with_shield"])
        state.discarded_tiles = list(discarded.elements())
        search = MonteCarloSearch()
        result = search.search(game.get_observation(0), game.get_possible_actions(), Random(5))
        self.assertEqual(result.visits, {PassAction(): 0})
        self.assertEqual(result.policy, {PassAction(): 1.0})
        world = WorldSampler(game.get_observation(0)).sample(Random(5))
        replaced = StateUpdater.apply_action(world, PassAction())
        self.assertEqual(replaced.current_player, 0)
        self.assertEqual(replaced.phase, GamePhase.TILES)
        self.assertEqual(replaced.next_tile.description, "chapel")
        self.assertEqual(replaced.deck, [])
        self.assertEqual(replaced.discarded_tiles[-1], "full_city_with_shield")

    def test_last_move_can_be_by_starter_but_equal_scores_go_to_second_seat(self):
        game = CarcassonneGame(seed=7)
        game.state.held_tiles = [base_tiles["chapel"], None]
        game.state.deck = []
        with self.assertRaises(ValueError):
            game.get_winner()
        world = WorldSampler(game.get_observation(0)).sample(Random(4))
        placement = game.get_possible_actions()[0]
        placed = StateUpdater.apply_action(world, placement)
        self.assertEqual(placed.current_player, 0)
        self.assertEqual(placed.phase, GamePhase.MEEPLES)
        self.assertFalse(placed.is_terminated())
        final = StateUpdater.apply_action(placed, PassAction())
        self.assertTrue(final.is_terminated())
        self.assertEqual(final.scores, [0, 0])
        self.assertEqual(_terminal_value(final, 0), -1.0)
        self.assertEqual(_terminal_value(final, 1), 1.0)
        game.step(0, placement)
        game.step(0, PassAction())
        self.assertEqual(game.get_winner(), 1)
        final.first_player = 1
        self.assertEqual(CarcassonneGameState.from_json(final.to_json()).first_player, 1)
        self.assertEqual(_terminal_value(final, 0), 1.0)
        self.assertEqual(winner_from_scores([1, 0]), 0)

    def test_unplaceable_tile_with_empty_pile_skips_to_other_seat(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        start = state.starting_position
        state.board[start.row][start.column] = base_tiles["chapel"]
        state.held_tiles = [base_tiles["full_city_with_shield"], base_tiles["chapel"]]
        state.deck = []
        discarded = Counter(base_tile_counts)
        discarded.subtract(["chapel", "chapel", "full_city_with_shield"])
        state.discarded_tiles = list(discarded.elements())
        world = WorldSampler(game.get_observation(0)).sample(Random(5))
        skipped = StateUpdater.apply_action(world, PassAction())
        self.assertEqual(skipped.current_player, 1)
        self.assertEqual(skipped.next_tile.description, "chapel")
        self.assertFalse(skipped.is_terminated())
