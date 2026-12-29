"""Collect self-play, fit the model, and verify a deliberately small CPU run."""

import argparse
import json
import signal
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, CancelledError, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from queue import Empty
from random import Random

import keras
import numpy as np

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.carcassonne_game_state import action_to_json
from carcassonne.game_statistics import GameStatistics
from carcassonne.objects.actions.action import Action
from carcassonne.objects.actions.tile_action import TileAction
from carcassonne.objects.game_phase import GamePhase

from .device import add_device_argument, configure_device
from .encoding import EncodedPosition, encode_position
from .model import Outcome, PolicyValueModel, TrainingExample
from .progress import TrainingProgress
from .search import MonteCarloSearch, SearchConfig


@dataclass(frozen=True)
class SelfPlayGame:
    scores: tuple[int, int]
    first_player: int
    winner: int
    examples: tuple[TrainingExample, ...]
    moves: tuple[dict, ...]
    summary: tuple[dict, ...]

    def replay(self, seed: int) -> dict:
        return {"format_version": 1, "seed": seed, "first_player": self.first_player,
                "scores": self.scores, "winner": self.winner, "summary": self.summary, "moves": self.moves}


@dataclass(frozen=True)
class IterationResult:
    games: tuple[SelfPlayGame, ...]
    metrics: tuple[dict[str, float], ...]
    game_seeds: tuple[int, ...] = ()


def play_self_game(game: CarcassonneGame, search: MonteCarloSearch, *,
                   search_rng: Random, move_rng: Random,
                   on_progress: Callable[[int, int], None] | None = None,
                   cancelled: Callable[[], bool] | None = None) -> SelfPlayGame:
    examples: list[tuple[int, EncodedPosition, dict[Action, float]]] = []
    moves: list[dict] = []
    statistics = GameStatistics(game.state.players)
    if on_progress is not None:
        total_tiles = len(game.state.deck) + sum(tile is not None for tile in game.state.held_tiles)
        total_tiles += int(game.state.phase == GamePhase.MEEPLES)
        resolved = 0
        on_progress(resolved, total_tiles)
    while not game.is_finished():
        if cancelled is not None and cancelled():
            raise CancelledError()
        player = game.get_current_player()
        observation = game.get_observation(player)
        actions = game.get_possible_actions()
        result = search.search(observation, actions, search_rng, explore=True)
        position = result.encoded_position
        if position is None:
            position = encode_position(observation, actions)
        examples.append((player, position, result.policy))
        selected = move_rng.choices(actions, weights=[result.policy[action] for action in actions])[0]
        game.step(player, selected, statistics=statistics)
        move = {"number": len(moves) + 1, "player": player, "phase": observation["phase"],
                "action": action_to_json(selected), "scores": tuple(game.state.scores)}
        if len(game.state.discarded_tiles) > len(observation["discarded_tiles"]):
            move["discarded_tile"] = game.state.discarded_tiles[-1]
        moves.append(move)
        # A placement finishes after the meeple choice. Discards also resolve a tile.
        if on_progress is not None and not isinstance(selected, TileAction):
            resolved += 1
            on_progress(resolved, total_tiles)

    scores = tuple(game.state.scores)
    first_player = game.state.first_player
    winner = game.get_winner()
    training_examples = tuple(
        TrainingExample(position, policy, Outcome.from_scores(scores, player, first_player=first_player))
        for player, position, policy in examples
    )
    summary = statistics.summary(scores, winner)
    return SelfPlayGame(scores, first_player, winner, training_examples, tuple(moves), summary)


def _initialize_worker(config: SearchConfig, checkpoint: Path | None, progress_messages, stopped) -> None:
    global _worker_search, _worker_progress, _worker_stopped
    # The parent handles Ctrl+C and lets each worker stop between decisions.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    configure_device("cpu", threads=3)
    model = PolicyValueModel.load(checkpoint) if checkpoint is not None else None
    _worker_search = MonteCarloSearch(config, model=model)
    _worker_progress = progress_messages
    _worker_stopped = stopped


def _play_game_in_worker(number: int, game_seed: int, search_seed: int, move_seed: int) -> SelfPlayGame:
    def report_progress(resolved: int, total: int) -> None:
        _worker_progress.put((number, resolved, total))

    return play_self_game(CarcassonneGame(seed=game_seed), _worker_search,
                          search_rng=Random(search_seed), move_rng=Random(move_seed),
                          on_progress=report_progress if _worker_progress is not None else None,
                          cancelled=_worker_stopped.is_set)


def _drain_progress(messages, progress: TrainingProgress) -> None:
    while True:
        try:
            message = messages.get_nowait()
        except Empty:
            return
        progress.game(*message)


def _collect_with_workers(config: SearchConfig, checkpoint: Path | None, jobs: tuple[tuple[int, int, int], ...],
                          workers: int, progress: TrainingProgress | None) -> list[SelfPlayGame]:
    context = get_context("spawn")
    stopped = context.Event()
    messages = context.Queue() if progress is not None else None
    played = {}
    try:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=context,
                                 initializer=_initialize_worker, initargs=(config, checkpoint, messages, stopped)) as pool:
            pending = {}
            try:
                for number, job in enumerate(jobs, start=1):
                    pending[pool.submit(_play_game_in_worker, number, *job)] = number
                while pending:
                    completed, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    if progress is not None:
                        _drain_progress(messages, progress)
                    for future in completed:
                        number = pending.pop(future)
                        played[number] = future.result()
            except BaseException:
                stopped.set()
                for future in pending:
                    future.cancel()
                raise
        if progress is not None:
            _drain_progress(messages, progress)
    finally:
        if messages is not None:
            messages.close()
            messages.join_thread()
    return [played[number] for number in range(1, len(jobs) + 1)]


def run_iteration(model: PolicyValueModel, *, seed: int, search_config: SearchConfig = SearchConfig(),
                  games: int = 1, batch_size: int = 8, updates: int = 1,
                  progress: TrainingProgress | None = None, workers: int | None = None,
                  worker_checkpoint: Path | None = None) -> IterationResult:
    """Freeze one model during collection, then train on the positions from this iteration."""
    if min(games, batch_size, updates) < 1:
        raise ValueError("Games, batch size, and updates must all be positive.")
    master = Random(seed)
    game_rng, search_rng, move_rng, batch_rng = (Random(master.getrandbits(64)) for _ in range(4))
    # From scratch, generate the first targets with rules and bounded rollouts.
    trained_model = model if int(model.network.optimizer.iterations) > 0 else None
    game_seeds = tuple(game_rng.getrandbits(64) for _ in range(games))
    if workers is None:
        search = MonteCarloSearch(search_config, model=trained_model)
        played = []
        for number, game_seed in enumerate(game_seeds, start=1):
            on_progress = partial(progress.game, number) if progress is not None else None
            played.append(play_self_game(CarcassonneGame(seed=game_seed), search, search_rng=search_rng,
                                         move_rng=move_rng, on_progress=on_progress))
    else:
        if workers < 1:
            raise ValueError("Self-play workers must be positive.")
        if trained_model is not None and worker_checkpoint is None:
            raise ValueError("Self-play workers need the iteration's starting checkpoint.")
        checkpoint = worker_checkpoint if trained_model is not None else None
        jobs = tuple((game_seed, search_rng.getrandbits(64), move_rng.getrandbits(64)) for game_seed in game_seeds)
        played = _collect_with_workers(search_config, checkpoint, jobs, workers, progress)
    examples = [example for game in played for example in game.examples]
    metrics = []
    if progress is not None:
        progress.update(0)
    for update in range(1, updates + 1):
        metrics.append(model.train_batch(batch_rng.sample(examples, min(batch_size, len(examples)))))
        if progress is not None:
            progress.update(update)
    return IterationResult(tuple(played), tuple(metrics), game_seeds)


def run_smoke(seed: int, output_dir: Path) -> dict:
    """One full game and one weight update, with a saved and reloaded checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=False)
    keras.utils.set_random_seed(seed)
    model = PolicyValueModel()
    config = SearchConfig()
    print(f"Collecting one self-play game with seed {seed} and {config.simulations} simulations per move.", flush=True)
    result = run_iteration(model, seed=seed, search_config=config)
    game = result.games[0]
    if not all(np.isfinite(value) for value in result.metrics[0].values()):
        raise RuntimeError("The smoke training update produced a non-finite loss.")
    print(f"Completed {len(game.examples)} decisions, final scores {game.scores}, winner seat {game.winner}.", flush=True)

    position = game.examples[0].position
    before = model.predict(position)
    checkpoint = output_dir / "model.keras"
    model.save(checkpoint)
    restored = PolicyValueModel.load(checkpoint)
    after = restored.predict(position)
    np.testing.assert_allclose(list(before.policy.values()), list(after.policy.values()), atol=1e-6)
    np.testing.assert_allclose(list(before.outcomes.values()), list(after.outcomes.values()), atol=1e-6)
    updates = int(restored.network.optimizer.iterations)
    if updates != 1:
        raise RuntimeError(f"Expected one optimizer update, found {updates}.")
    replay_path = output_dir / "game-000001.json"
    replay_path.write_text(json.dumps(game.replay(result.game_seeds[0]), indent=2) + "\n", encoding="utf-8")
    report = {"seed": seed, "search": asdict(config), "scores": game.scores, "winner": game.winner,
              "first_player": game.first_player, "examples": len(game.examples), "batch_size": 8,
              "updates": updates, "metrics": result.metrics[0], "checkpoint": checkpoint.name,
              "replay": replay_path.name}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run exactly one game and one weight update.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, help="New directory for the checkpoint, report, and replay.")
    add_device_argument(parser)
    args = parser.parse_args()
    if not args.smoke:
        parser.print_help()
        return 0
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    output = args.output_dir or (Path("runs") / f"smoke-{args.seed}")
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    try:
        device = configure_device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"TensorFlow device {device}", file=sys.stderr, flush=True)
    report = run_smoke(args.seed, output)
    print(f"Verified {report['updates']} optimizer update and reloaded {output / report['checkpoint']}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
