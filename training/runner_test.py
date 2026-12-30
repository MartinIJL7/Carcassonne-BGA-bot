import json
import unittest
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.carcassonne_game_state import action_to_json
from carcassonne.tile_sets.base_deck import base_tiles

from . import evaluation, runner
from .device import configure_device
from .encoding import encode_position
from .model import Outcome, PolicyValueModel, TrainingExample, build_model
from .progress import TrainingProgress
from .search import SearchConfig, SearchResult
from .self_play import IterationResult, SelfPlayGame


class TestRunner(unittest.TestCase):
    def test_resume_replays_interrupted_iteration_from_the_last_checkpoint(self):
        game = CarcassonneGame(seed=7)
        actions = game.get_possible_actions()
        position = encode_position(game.get_observation(0), actions)
        example = TrainingExample(position, {actions[0]: 1.0}, Outcome.LOSS)
        starts = []
        summary = tuple({"player": player, "rank": rank, "score": 0,
                         "points": {"roads": 0, "cities": 0, "monasteries": 0, "fields": 0},
                         "meeples_placed": 0, "remaining_meeples": 7}
                        for player, rank in enumerate((2, 1)))

        def tiny_iteration(model, *, seed, search_config, games, batch_size, updates, progress, workers,
                           worker_checkpoint):
            starts.append((seed, int(model.network.optimizer.iterations)))
            metrics = tuple(model.train_batch([example]) for _ in range(updates))
            move = {"number": 1, "player": 0, "phase": "tiles", "action": action_to_json(actions[0]),
                    "scores": (0, 0)}
            played = SelfPlayGame((0, 0), 0, 1, (example,), (move,), summary)
            return IterationResult((played,) * games, metrics, tuple(seed + n for n in range(1, games + 1)))

        def interrupted_save(model, path):
            path.write_bytes(b"incomplete checkpoint")
            raise OSError("interrupted test save")

        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            run = Path(temp) / "run"
            config = runner.RunConfig(seed=13, games=2, search=SearchConfig(simulations=1, max_depth=1))
            with patch.object(runner, "run_iteration", side_effect=tiny_iteration):
                with patch.object(runner, "PolicyValueModel", wraps=PolicyValueModel) as model_type:
                    model_type.side_effect = lambda: PolicyValueModel(build_model(channels=8, blocks=1))
                    first = runner.start_run(run, target_iterations=1, config=config)
                initial = run / "iteration-000000" / "model.keras"
                self.assertEqual(int(PolicyValueModel.load(initial).network.optimizer.iterations), 0)
                first_contents = first.read_bytes()
                with self.assertRaises(FileExistsError):
                    runner.start_run(run, target_iterations=1, config=config)
                with runner._run_lock(run):
                    with self.assertRaisesRegex(RuntimeError, "already writing"):
                        runner.resume_run(run, target_iterations=2)

                with patch.object(PolicyValueModel, "save", new=interrupted_save):
                    with self.assertRaisesRegex(OSError, "interrupted test save"):
                        runner.resume_run(run, target_iterations=2)
                self.assertFalse((run / "iteration-000002").exists())
                # A killed process may leave a staging folder without publishing an iteration.
                leftover = run / ".pending-interrupted" / "contents"
                leftover.mkdir(parents=True)
                (leftover / "model.keras").write_bytes(b"incomplete checkpoint")

                second = runner.resume_run(run, target_iterations=2)
                self.assertEqual(runner.resume_run(run, target_iterations=2), second)
                self.assertEqual(starts[1], starts[2])
                self.assertNotEqual(starts[0][0], starts[1][0])
                self.assertEqual([start[1] for start in starts], [0, 1, 1])
                self.assertEqual(first.read_bytes(), first_contents)
                self.assertEqual(int(PolicyValueModel.load(second).network.optimizer.iterations), 2)
                report = json.loads(second.with_name("report.json").read_text(encoding="utf-8"))
                self.assertEqual(report["optimizer_iterations"], 2)
                self.assertEqual(report["games"][0]["seed"], starts[-1][0] + 1)
                self.assertEqual([game["replay"] for game in report["games"]], ["game-000001.json", "game-000002.json"])
                for game in report["games"]:
                    replay = json.loads(second.with_name(game["replay"]).read_text(encoding="utf-8"))
                    self.assertEqual(replay["seed"], game["seed"])
                    self.assertEqual(replay["moves"][0]["action"], action_to_json(actions[0]))
                    self.assertEqual(replay["summary"], list(summary))

                settings = json.loads((run / "run.json").read_text(encoding="utf-8"))
                settings.update(games=3, updates=2)
                (run / "run.json").write_text(json.dumps(settings), encoding="utf-8")
                third = runner.resume_run(run, target_iterations=3)
                third_report = json.loads(third.with_name("report.json").read_text(encoding="utf-8"))
                self.assertEqual(third_report["optimizer_iterations"], 4)
                self.assertEqual(len(third_report["games"]), 3)
                self.assertEqual(len(third_report["metrics"]), 2)
                self.assertEqual(runner.resume_run(run, target_iterations=3), third)

                third.write_bytes(b"corrupt completed checkpoint")
                with self.assertRaisesRegex(ValueError, "Cannot load checkpoint.*iteration-000003"):
                    runner.resume_run(run, target_iterations=4)


class TestDevice(unittest.TestCase):
    def test_gpu_request_fails_if_tensorflow_detects_no_gpu(self):
        with patch("training.device.tf.config.list_physical_devices", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "TensorFlow cannot see a GPU"):
                configure_device("gpu")


class TestTrainingProgress(unittest.TestCase):
    def test_interleaved_games_contribute_to_overall_progress(self):
        terminal = StringIO()
        progress = TrainingProgress(1, 1, 2, 1, stream=terminal)
        progress.game(2, 0, 71)
        progress.game(1, 36, 71)
        progress.game(2, 36, 71)
        progress.game(1, 71, 71)
        progress.game(2, 71, 71)
        percentages = [line.rsplit(' ', 1)[-1] for line in terminal.getvalue().splitlines()]
        self.assertEqual(percentages, ["0%", "25%", "50%", "74%", "98%"])

    def test_resumed_progress_reaches_completion_after_saving(self):
        terminal = StringIO()
        with patch.object(terminal, "isatty", return_value=True):
            with TrainingProgress(2, 2, 2, 1, stream=terminal) as progress:
                progress.game(1, 0, 71)
                progress.game(2, 21, 71)
                progress.game(2, 71, 71)
                self.assertNotIn("\n", terminal.getvalue())
                progress.update(1)
                progress.saving()
                self.assertNotIn("Overall 100%", terminal.getvalue())
                progress.complete("Saved checkpoint")

        output = terminal.getvalue()
        self.assertIn("\rIteration 2/2 | Games 0/2 complete, 1 active [----------] 0% | Overall 50%", output)
        self.assertIn("Games 0/2 complete, 2 active [#---------] 14%", output)
        self.assertTrue(output.rstrip().endswith("Saved checkpoint | Overall 100%"))


class TestEvaluation(unittest.TestCase):
    def test_pairs_use_one_shuffle_in_both_seats_and_resolve_ties(self):
        deal_seeds = []
        searchers = []
        candidate, opponent = object(), object()

        def short_game(seed):
            deal_seeds.append(seed)
            game = CarcassonneGame(seed=seed)
            game.state.held_tiles = [base_tiles["chapel"], base_tiles["chapel"]]
            game.state.deck = []
            game.state.meeples = [0, 0]
            return game

        class ObservedSearch:
            def __init__(self, config, model):
                self.config = config
                self.model = model
                self.calls = []
                searchers.append(self)

            def search(self, observation, actions, rng, *, explore):
                self.calls.append((observation["player"], observation["current_player"],
                                   observation["opponent_tile"], explore))
                return SearchResult({action: int(action == actions[0]) for action in actions}, {})

        config = SearchConfig(simulations=1, max_depth=2)
        replays = []
        with patch.object(evaluation, "CarcassonneGame", side_effect=short_game), \
             patch.object(evaluation, "MonteCarloSearch", new=ObservedSearch):
            random_report = evaluation.evaluate(candidate, pairs=1, seed=17, search_config=config)
            checkpoint_report = evaluation.evaluate(candidate, opponent, pairs=1, seed=17, search_config=config,
                                                    replays=replays)

        self.assertEqual(deal_seeds, [deal_seeds[0]] * 4)
        self.assertEqual(random_report["opponent"], "random")
        self.assertEqual(checkpoint_report["opponent"], "checkpoint")
        self.assertEqual([searcher.model for searcher in searchers], [candidate, candidate, opponent])
        for searcher in searchers:
            self.assertEqual(searcher.config, config)
            self.assertEqual(set(searcher.calls), {(0, 0, None, False), (1, 1, None, False)})
        for report in (random_report, checkpoint_report):
            self.assertEqual([row["candidate_seat"] for row in report["games"]], [0, 1])
            self.assertEqual([row["winner"] for row in report["games"]], [1, 1])
            self.assertEqual(report["overall"]["win_rate"], 0.5)
            self.assertEqual(report["overall"]["average_score_difference"], 0)
            self.assertEqual(report["by_seat"]["first"]["losses"], 1)
            self.assertEqual(report["by_seat"]["second"]["wins"], 1)
        self.assertEqual(len(replays), 2)
        self.assertEqual([replay["candidate_seat"] for replay in replays], [0, 1])
        self.assertEqual([len(replay["moves"]) for replay in replays], [4, 4])
        self.assertEqual([replay["winner"] for replay in replays], [1, 1])

    def test_random_opponent_uses_seeded_legal_choices(self):
        game = CarcassonneGame(seed=7)
        actions = game.get_possible_actions()
        observation = game.get_observation(0)
        expected = Random(21)
        actual = Random(21)
        self.assertEqual([evaluation._choose_action(None, observation, actions, actual) for _ in range(10)],
                         [expected.choice(actions) for _ in range(10)])
