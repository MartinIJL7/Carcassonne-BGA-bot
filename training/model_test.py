import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import keras
import numpy as np

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.carcassonne_game_state import CarcassonneGameState, action_from_json
from carcassonne.objects.actions.meeple_action import MeepleAction
from carcassonne.objects.actions.pass_action import PassAction
from carcassonne.objects.actions.tile_action import TileAction
from carcassonne.objects.meeple_type import MeepleType
from carcassonne.objects.side import Side
from carcassonne.objects.terrain_type import TerrainType
from carcassonne.tile_sets.base_deck import base_tiles

from .encoding import encode_position
from .model import Outcome, PolicyValueModel, Prediction, TrainingExample, build_model
from .search import MonteCarloSearch, SearchConfig, SearchResult
from .self_play import play_self_game


def decision(game):
    return encode_position(game.get_observation(game.get_current_player()), game.get_possible_actions())


def long_game():
    game = CarcassonneGame(seed=7)
    state = game.state
    deck = [*state.held_tiles, *state.deck]
    opening = ["straight_road"] * 7 + ["straight_road_flowers"] + ["city_top_straight_road"] * 3
    ordered = []
    for name in [*opening, "three_split_road"]:
        tile = next(tile for tile in deck if tile.description == name)
        ordered.append(tile)
        deck.remove(tile)
    state.held_tiles = ordered[:2]
    state.deck = ordered[2:] + deck
    start = state.starting_position
    for distance in range(1, len(opening) + 1):
        player = game.get_current_player()
        placement = next(
            action for action in game.get_possible_actions()
            if isinstance(action, TileAction)
            and action.coordinate.row == start.row
            and action.coordinate.column == start.column + distance
            and action.tile.get_type(Side.RIGHT) == TerrainType.ROAD
        )
        game.step(player, placement)
        game.step(player, PassAction())
    return game


class TestPolicyValueModel(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(7)
        self.model = PolicyValueModel(build_model(channels=16, blocks=1, learning_rate=0.003))

    def test_variable_board_and_actions_in_same_batch(self):
        game = CarcassonneGame(seed=7)
        opening = decision(game)
        game.step(0, opening.actions[0])
        meeple = decision(game)
        wide_game = long_game()
        wide = decision(wide_game)
        self.assertGreater(wide.board.shape[1], 10)
        self.assertGreater(wide.action_squares[:, 1].max(), 10)
        self.assertIn(PassAction(), meeple.actions)
        self.assertTrue(any(isinstance(action, MeepleAction) and action.meeple_type == MeepleType.FARMER
                            for action in meeple.actions))

        for position, batched in zip((opening, meeple, wide), self.model.predict_batch([opening, meeple, wide])):
            alone = self.model.predict(position)
            self.assertEqual(list(batched.policy), list(position.actions))
            self.assertAlmostEqual(sum(batched.policy.values()), 1, places=6)
            self.assertAlmostEqual(sum(batched.outcomes.values()), 1, places=6)
            np.testing.assert_allclose(list(batched.policy.values()), list(alone.policy.values()), atol=1e-6)
            np.testing.assert_allclose(list(batched.outcomes.values()), list(alone.outcomes.values()), atol=1e-6)

    def test_hidden_hand_and_pile_do_not_affect_predictions(self):
        game = CarcassonneGame(seed=7)
        original = decision(game)
        state = game.state
        replacement = next(i for i, tile in enumerate(state.deck) if tile.description != state.held_tiles[1].description)
        state.held_tiles[1], state.deck[replacement] = state.deck[replacement], state.held_tiles[1]
        state.deck.reverse()
        changed = decision(game)
        np.testing.assert_array_equal(original.board, changed.board)
        np.testing.assert_array_equal(original.game, changed.game)
        np.testing.assert_array_equal(original.action_features, changed.action_features)
        for first, second in zip(original.action_fields, changed.action_fields):
            np.testing.assert_array_equal(first, second)
        self.assertEqual(self.model.predict(original), self.model.predict(changed))
        with self.assertRaisesRegex(ValueError, "acting player's observation"):
            encode_position(game.get_observation(1), game.get_possible_actions())

    def test_forced_discard_and_replacement_use_engine_actions(self):
        game = CarcassonneGame(seed=7)
        state = game.state
        start = state.starting_position
        state.board[start.row][start.column] = base_tiles["chapel"]
        state.next_tile = base_tiles["full_city_with_shield"]
        state.deck = [base_tiles["chapel"]]
        self.assertEqual(self.model.predict(decision(game)).policy, {PassAction(): 1.0})
        game.step(0, PassAction())
        self.assertEqual(game.get_current_player(), 0)
        self.assertTrue(all(isinstance(action, TileAction) for action in self.model.predict(decision(game)).policy))

    def test_training_and_checkpoint_on_different_board_sizes(self):
        opening = decision(CarcassonneGame(seed=7))
        wide = decision(long_game())
        self.assertEqual(Outcome.from_scores([24, 21], 0), Outcome.WIN)
        self.assertEqual(Outcome.from_scores([24, 21], 1), Outcome.LOSS)
        self.assertEqual(Outcome.from_scores([24, 24], 0), Outcome.LOSS)
        self.assertEqual(Outcome.from_scores([24, 24], 1), Outcome.WIN)
        self.assertEqual(Outcome.from_scores([24, 24], 0, first_player=1), Outcome.WIN)
        examples = [TrainingExample(opening, {opening.actions[0]: 1}, Outcome.WIN),
                    TrainingExample(wide, {wide.actions[-1]: 1}, Outcome.LOSS)]
        initial = self.model.train_batch(examples)
        for _ in range(9):
            trained = self.model.train_batch(examples)
        self.assertLess(trained["policy_loss"], initial["policy_loss"])
        self.assertLess(trained["value_loss"], initial["value_loss"])

        before = self.model.predict(wide)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            checkpoint = Path(directory) / "model.keras"
            self.model.save(checkpoint)
            restored = PolicyValueModel.load(checkpoint)
            after = restored.predict(wide)
            np.testing.assert_allclose(list(before.policy.values()), list(after.policy.values()), atol=1e-6)
            np.testing.assert_allclose(list(before.outcomes.values()), list(after.outcomes.values()), atol=1e-6)
            self.assertEqual(int(restored.network.optimizer.iterations), 10)
            self.assertTrue(np.isfinite(restored.train_batch(examples)["loss"]))

    def test_self_play_labels_both_players_on_equal_scores(self):
        class PassMeeples:
            def __init__(self):
                self.positions = []

            def search(self, observation, actions, rng, *, explore):
                selected = PassAction() if PassAction() in actions else actions[0]
                position = encode_position(observation, actions) if len(actions) > 1 else None
                self.positions.append(position)
                return SearchResult(dict.fromkeys(actions, 0), {action: float(action == selected) for action in actions},
                                    encoded_position=position)

        game = CarcassonneGame(seed=7)
        start = game.state.starting_position
        game.state.board[start.row][start.column] = base_tiles["chapel"]
        game.state.held_tiles = [base_tiles["full_city_with_shield"], base_tiles["chapel"]]
        game.state.deck = [base_tiles["chapel"]]
        replayed = CarcassonneGame(seed=7)
        replayed.state = CarcassonneGameState.from_json(game.state.to_json())
        progress = []
        search = PassMeeples()
        with patch("training.self_play.encode_position", wraps=encode_position) as encoded:
            result = play_self_game(game, search, search_rng=Random(1), move_rng=Random(2),
                                    on_progress=lambda resolved, total: progress.append((resolved, total)))
        self.assertEqual(encoded.call_count, sum(position is None for position in search.positions))
        for position, example in zip(search.positions, result.examples, strict=True):
            if position is not None:
                self.assertIs(example.position, position)
        self.assertEqual(progress, [(0, 3), (1, 3), (2, 3), (3, 3)])
        self.assertEqual(result.scores, (0, 0))
        self.assertEqual(result.winner, 1)
        self.assertEqual([row["rank"] for row in result.summary], [2, 1])
        self.assertEqual([row["meeples_placed"] for row in result.summary], [0, 0])
        self.assertEqual([row["remaining_meeples"] for row in result.summary], [7, 7])
        self.assertEqual([example.outcome for example in result.examples],
                         [Outcome.LOSS, Outcome.LOSS, Outcome.LOSS, Outcome.WIN, Outcome.WIN])
        self.assertEqual([example.position.game[-1] for example in result.examples], [0, 0, 0, 1, 1])
        self.assertEqual([move["phase"] for move in result.moves], ["tiles", "tiles", "meeples", "tiles", "meeples"])
        self.assertEqual(result.moves[0]["discarded_tile"], "full_city_with_shield")
        self.assertNotIn("discarded_tile", result.moves[2])
        for move in result.moves:
            replayed.step(move["player"], action_from_json(move["action"]))
            self.assertEqual(tuple(replayed.state.scores), move["scores"])
        self.assertEqual(replayed.state.to_json(), game.state.to_json())

    def test_model_guided_search_can_evaluate_both_seats(self):
        class ObservedEvaluator:
            def __init__(self):
                self.seats = set()
                self.positions = []

            def predict(self, position):
                self.seats.add(int(position.game[-1]))
                self.positions.append(position)
                probability = 1 / len(position.actions)
                return Prediction(dict.fromkeys(position.actions, probability), {Outcome.LOSS: 0.4, Outcome.WIN: 0.6})

        game = CarcassonneGame(seed=7)
        game.step(0, game.get_possible_actions()[0])
        actions = game.get_possible_actions()
        evaluator = ObservedEvaluator()
        search = MonteCarloSearch(SearchConfig(simulations=2, max_depth=3), model=evaluator)
        result = search.search(game.get_observation(0), actions, Random(5))
        self.assertEqual(evaluator.seats, {0, 1})
        self.assertIs(result.encoded_position, evaluator.positions[0])
        self.assertEqual(sum(result.visits.values()), 2)
        self.assertAlmostEqual(sum(result.policy.values()), 1)


if __name__ == "__main__":
    unittest.main()
