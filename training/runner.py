"""Start, resume, and evaluate local Carcassonne training runs."""

import argparse
import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from errno import EACCES, EAGAIN, EDEADLK
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import keras

from .device import add_device_argument, configure_device
from .evaluation import evaluate
from .model import PolicyValueModel
from .progress import TrainingProgress
from .search import SearchConfig
from .self_play import run_iteration

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@dataclass(frozen=True)
class RunConfig:
    seed: int = 7
    games: int = 1
    updates: int = 1
    batch_size: int = 8
    search: SearchConfig = SearchConfig()

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an integer between 0 and 4294967295.")
        if any(type(value) is not int or value < 1 for value in (self.games, self.updates, self.batch_size)):
            raise ValueError("Games, updates, and batch size must be positive integers.")
        if any(type(value) is not int for value in (self.search.simulations, self.search.max_depth)):
            raise ValueError("Simulation count and search depth must be integers.")


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error


@contextmanager
def _publish_directory(target: Path):
    """Publish the checkpoint, report, and replays together using a same-filesystem rename."""
    if target.exists():
        raise FileExistsError(f"Directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=target.parent) as temp:
        staged = Path(temp) / "contents"
        staged.mkdir()
        yield staged
        if target.exists():
            raise FileExistsError(f"Directory already exists: {target}")
        staged.rename(target)


@contextmanager
def _run_lock(run_dir: Path):
    # The OS releases the lock on exit, even if an interrupted process leaves this file behind.
    with (run_dir / "runner.lock").open("r+b") as lock:
        try:
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (EACCES, EAGAIN, EDEADLK):
                raise RuntimeError(f"Another process is already writing to {run_dir}.") from error
            raise
        yield


def _iteration_dir(run_dir: Path, number: int) -> Path:
    return run_dir / f"iteration-{number:06d}"


def _latest_iteration(run_dir: Path) -> int:
    numbers = []
    for path in run_dir.iterdir():
        match = re.fullmatch(r"iteration-([0-9]{6,})", path.name)
        if match is not None:
            number = int(match[1])
            if not path.is_dir() or path.name != _iteration_dir(run_dir, number).name:
                raise ValueError(f"Invalid checkpoint directory: {path}")
            numbers.append(number)
    numbers.sort()
    if not numbers or any(number != index for index, number in enumerate(numbers)):
        raise ValueError(f"Checkpoint history in {run_dir} is missing one or more completed iterations.")
    return numbers[-1]


def _save_checkpoint(run_dir: Path, iteration: int, model: PolicyValueModel, report: dict,
                     replays: dict[str, dict] | None = None) -> None:
    with _publish_directory(_iteration_dir(run_dir, iteration)) as staged:
        checkpoint = staged / "model.keras"
        model.save(checkpoint)
        with checkpoint.open("r+b") as file:
            os.fsync(file.fileno())
        if replays:
            for name, replay in replays.items():
                _write_json(staged / name, replay)
        _write_json(staged / "report.json", report)


def _load_model(path: Path) -> PolicyValueModel:
    try:
        return PolicyValueModel.load(path)
    except Exception as error:
        raise ValueError(f"Cannot load checkpoint {path}: {error}") from error


def _load_config(run_dir: Path) -> RunConfig:
    path = run_dir / "run.json"
    data = _read_json(path)
    if data.pop("format_version", None) != 1:
        raise ValueError(f"Unsupported training run format in {path}.")
    try:
        return RunConfig(search=SearchConfig(**data.pop("search")), **data)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid training settings in {path}: {error}") from error


def _train_iteration(model: PolicyValueModel, config: RunConfig, iteration: int,
                     progress: TrainingProgress, workers: int | None, checkpoint: Path) -> tuple[dict, dict[str, dict]]:
    seed = Random(f"training:{config.seed}:{iteration}").getrandbits(64)
    keras.utils.set_random_seed(seed % 2**32)
    started = perf_counter()
    starting_steps = int(model.network.optimizer.iterations)
    result = run_iteration(model, seed=seed, search_config=config.search, games=config.games,
                           batch_size=config.batch_size, updates=config.updates, progress=progress,
                           workers=workers, worker_checkpoint=checkpoint)
    steps = int(model.network.optimizer.iterations)
    if steps != starting_steps + config.updates:
        raise RuntimeError(f"Unexpected optimizer step count after iteration {iteration}: {steps}.")
    if not all(isfinite(value) for metrics in result.metrics for value in metrics.values()):
        raise RuntimeError(f"Iteration {iteration} has a non-finite training loss.")
    games = []
    replays = {}
    for number, (deal_seed, game) in enumerate(zip(result.game_seeds, result.games, strict=True), start=1):
        name = f"game-{number:06d}.json"
        replays[name] = game.replay(deal_seed)
        games.append({"seed": deal_seed, "scores": game.scores, "winner": game.winner,
                      "first_player": game.first_player, "examples": len(game.examples), "replay": name})
    report = {"iteration": iteration, "seed": seed, "optimizer_iterations": steps,
              "games": games, "metrics": result.metrics, "elapsed_seconds": perf_counter() - started}
    if workers is not None:
        report["self_play_workers"] = min(workers, config.games)
    return report, replays


def _require_target(target_iterations: int) -> None:
    if type(target_iterations) is not int or target_iterations < 1:
        raise ValueError("The target iteration count must be a positive integer.")


def start_run(run_dir: Path, target_iterations: int, config: RunConfig = RunConfig(), *,
              workers: int | None = None) -> Path:
    """Create a fresh run and train through the requested total iteration count."""
    _require_target(target_iterations)
    with _publish_directory(run_dir) as staged:
        _write_json(staged / "run.json", {"format_version": 1, **asdict(config)})
        (staged / "runner.lock").write_bytes(b"\0")
        keras.utils.set_random_seed(config.seed)
        _save_checkpoint(staged, 0, PolicyValueModel(), {"iteration": 0, "optimizer_iterations": 0})
    return resume_run(run_dir, target_iterations, workers=workers)


def resume_run(run_dir: Path, target_iterations: int, *, workers: int | None = None) -> Path:
    """Restore the latest committed optimizer and repeat any uncommitted iteration."""
    _require_target(target_iterations)
    config = _load_config(run_dir)
    with _run_lock(run_dir):
        latest = _latest_iteration(run_dir)
        previous = _iteration_dir(run_dir, latest)
        report = _read_json(previous / "report.json")
        expected = report.get("optimizer_iterations")
        if type(expected) is not int or expected < 0 or report.get("iteration") != latest:
            raise ValueError(f"Checkpoint report disagrees with the run settings in {previous}.")
        if latest == 0:
            valid_steps = expected == 0
        else:
            previous_report = _read_json(_iteration_dir(run_dir, latest - 1) / "report.json")
            previous_steps = previous_report.get("optimizer_iterations")
            metrics = report.get("metrics")
            valid_steps = (previous_report.get("iteration") == latest - 1 and
                           type(previous_steps) is int and previous_steps >= 0 and
                           isinstance(metrics, list) and len(metrics) > 0 and
                           expected == previous_steps + len(metrics))
        if not valid_steps:
            raise ValueError(f"Checkpoint report disagrees with the run history in {previous}.")
        model = _load_model(previous / "model.keras")
        if int(model.network.optimizer.iterations) != expected:
            raise ValueError(f"Checkpoint optimizer disagrees with the report in {previous}.")
        for iteration in range(latest + 1, target_iterations + 1):
            with TrainingProgress(iteration, target_iterations, config.games, config.updates) as progress:
                report, replays = _train_iteration(model, config, iteration, progress, workers, previous / "model.keras")
                progress.saving()
                _save_checkpoint(run_dir, iteration, model, report, replays)
                previous = _iteration_dir(run_dir, iteration)
                progress.complete(f"Saved {previous} after {report['elapsed_seconds']:.1f}s.")
        return previous / "model.keras"


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def _search_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = SearchConfig()
    parser.add_argument("--simulations", type=_positive_int, default=defaults.simulations)
    parser.add_argument("--max-depth", type=_positive_int, default=defaults.max_depth)
    parser.add_argument("--exploration", type=float, default=defaults.exploration)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    start = commands.add_parser("start", help="Start a fresh run.")
    resume = commands.add_parser("resume", help="Resume from the last completed iteration.")
    for command in (start, resume):
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--iterations", type=_positive_int, required=True, help="Total iterations to reach.")
        command.add_argument("--workers", type=_positive_int,
                             help="CPU self-play processes, each with a repeatable per-game seed.")
        add_device_argument(command)
    start.add_argument("--seed", type=int, default=7)
    start.add_argument("--games", type=_positive_int, default=1, help="Games per iteration.")
    start.add_argument("--updates", type=_positive_int, default=1, help="Optimizer updates per iteration.")
    start.add_argument("--batch-size", type=_positive_int, default=8)
    _search_arguments(start)

    arena = commands.add_parser("evaluate", help="Play paired games against random or a checkpoint.")
    arena.add_argument("--checkpoint", type=Path, required=True)
    arena.add_argument("--opponent-checkpoint", type=Path, help="Omit to use the random legal opponent.")
    arena.add_argument("--pairs", type=_positive_int, default=4, help="Two games per pair, with swapped seats.")
    arena.add_argument("--seed", type=int, default=2027)
    arena.add_argument("--report", type=Path, help="Optional new JSON file for the results.")
    arena.add_argument("--workers", type=_positive_int, help="CPU evaluation processes.")
    add_device_argument(arena)
    _search_arguments(arena)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 0
    try:
        device = configure_device(args.device)
        print(f"TensorFlow device {device}", file=sys.stderr, flush=True)
        if args.command == "resume":
            path = resume_run(args.run_dir, args.iterations, workers=args.workers)
        else:
            search = SearchConfig(args.simulations, args.max_depth, args.exploration)
            if args.command == "start":
                config = RunConfig(args.seed, args.games, args.updates, args.batch_size, search)
                path = start_run(args.run_dir, args.iterations, config, workers=args.workers)
            else:
                report_path = args.report or (args.checkpoint.parent / "evaluations" / uuid4().hex / "report.json")
                if report_path.exists():
                    raise FileExistsError(f"Report already exists: {report_path}")
                replay_dir = report_path.with_name(report_path.stem + "-games")
                if replay_dir.exists():
                    raise FileExistsError(f"Replay directory already exists: {replay_dir}")
                opponent = _load_model(args.opponent_checkpoint) if args.opponent_checkpoint is not None else None
                with TrainingProgress(1, 1, args.pairs * 2, 0, stream=sys.stderr, label="Evaluation") as progress:
                    replays = []
                    report = evaluate(_load_model(args.checkpoint), opponent, pairs=args.pairs,
                                      seed=args.seed, search_config=search, progress=progress, workers=args.workers,
                                      candidate_path=args.checkpoint, opponent_path=args.opponent_checkpoint,
                                      replays=replays)
                    report["candidate_checkpoint"] = str(args.checkpoint)
                    if args.opponent_checkpoint is not None:
                        report["opponent_checkpoint"] = str(args.opponent_checkpoint)
                    progress.saving("Saving evaluation")
                    with _publish_directory(replay_dir) as staged:
                        for number, (game, replay) in enumerate(zip(report["games"], replays, strict=True), 1):
                            filename = f"game-{number:06d}.json"
                            _write_json(staged / filename, replay)
                            game["replay"] = f"{replay_dir.name}/{filename}"
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    _write_json(report_path, report)
                    progress.complete(f"Saved {report_path}")
                print(json.dumps(report, indent=2))
                return 0
        print(f"Latest checkpoint {path}", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Any completed iteration checkpoints are available to resume.\n")


if __name__ == "__main__":
    raise SystemExit(main())
