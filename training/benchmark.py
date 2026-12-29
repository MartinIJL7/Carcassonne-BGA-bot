"""Compare TensorFlow devices on fixed positions from a recorded self-play game."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.carcassonne_game_state import action_from_json, action_to_json
from carcassonne.objects.actions.action import Action

from .device import add_device_argument, configure_device
from .encoding import encode_position
from .model import Outcome
from .runner import _iteration_dir, _load_config, _load_model, _positive_int, _read_json, _write_json
from .search import MonteCarloSearch


def _sample_decisions(replay: dict) -> list[tuple[int, dict, list[Action]]]:
    game = CarcassonneGame(seed=replay["seed"])
    candidates = []
    for move in replay["moves"]:
        actions = game.get_possible_actions()
        if len(actions) > 1:
            candidates.append((move["number"], game.state))
        game.step(move["player"], action_from_json(move["action"]))
        if game.state.scores != move["scores"]:
            raise ValueError(f"Replay scores differ at move {move['number']}.")
    if not game.is_finished() or game.get_winner() != replay["winner"] or len(candidates) < 3:
        raise ValueError("The benchmark requires a complete replay with at least three choices.")

    # Sample an early, middle and late position with at least two legal actions.
    decisions = []
    for index in (0, len(candidates) // 2, len(candidates) - 1):
        number, state = candidates[index]
        game.state = state
        decisions.append((number, game.get_observation(game.get_current_player()), game.get_possible_actions()))
    return decisions


def benchmark(run_dir: Path, iteration: int, device: str) -> dict:
    config = _load_config(run_dir)
    directory = _iteration_dir(run_dir, iteration)
    report = _read_json(directory / "report.json")
    games = report.get("games", ())
    if not games or not games[0].get("replay"):
        raise ValueError(f"Iteration {iteration} has no recorded self-play game.")
    replay_path = directory / games[0]["replay"]
    decisions = _sample_decisions(_read_json(replay_path))
    checkpoint = directory / "model.keras"
    model = _load_model(checkpoint)
    search = MonteCarloSearch(config.search, model=model)
    rng = Random(config.seed)
    positions = []
    for number, observation, actions in decisions:
        encoded = encode_position(observation, actions)
        model.predict(encoded)  # Warm up the device for this position size.
        started = perf_counter()
        prediction = model.predict(encoded)
        prediction_seconds = perf_counter() - started
        search_rng, move_rng = Random(rng.getrandbits(64)), Random(rng.getrandbits(64))
        started = perf_counter()
        result = search.search(observation, actions, search_rng, explore=True)
        search_seconds = perf_counter() - started
        chosen = move_rng.choices(actions, weights=[result.policy[action] for action in actions])[0]
        positions.append({"move": number, "actions": [action_to_json(action) for action in actions],
                          "selected": action_to_json(chosen), "visits": [result.visits[action] for action in actions],
                          "prediction": [*(prediction.policy[action] for action in actions),
                                         *(prediction.outcomes[outcome] for outcome in Outcome)],
                          "prediction_seconds": prediction_seconds, "search_seconds": search_seconds})
        print(f"Move {number}: search took {search_seconds:.2f}s", file=sys.stderr, flush=True)

    return {"device": device, "seed": config.seed, "search": asdict(config.search),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "replay_sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest(), "positions": positions,
            "search_seconds": sum(position["search_seconds"] for position in positions)}


def compare_reports(reference: dict, candidate: dict) -> dict:
    for key in ("seed", "search", "checkpoint_sha256", "replay_sha256"):
        if reference[key] != candidate[key]:
            raise ValueError(f"The benchmark reports differ in {key}.")
    errors = []
    matching_visits = matching_moves = 0
    for first, second in zip(reference["positions"], candidate["positions"], strict=True):
        if first["move"] != second["move"] or first["actions"] != second["actions"]:
            raise ValueError("The benchmark reports contain different decisions or legal actions.")
        errors.extend(np.abs(np.asarray(first["prediction"]) - second["prediction"]))
        matching_visits += first["visits"] == second["visits"]
        matching_moves += first["selected"] == second["selected"]
    return {"reference_device": reference["device"], "reference_search_seconds": reference["search_seconds"],
            "search_speedup": reference["search_seconds"] / candidate["search_seconds"],
            "max_prediction_difference": float(max(errors)), "matching_visit_counts": matching_visits,
            "matching_moves": matching_moves}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--iteration", type=_positive_int, required=True)
    parser.add_argument("--report", type=Path, required=True, help="New JSON file for benchmark results.")
    parser.add_argument("--compare", type=Path, help="Compare with a report for the same run and iteration.")
    add_device_argument(parser)
    args = parser.parse_args()
    try:
        if args.report.exists():
            raise FileExistsError(f"Report already exists: {args.report}")
        reference = _read_json(args.compare) if args.compare else None
        device = configure_device(args.device)
        print(f"TensorFlow device {device}", file=sys.stderr, flush=True)
        report = benchmark(args.run_dir, args.iteration, device)
        if reference is not None:
            report["comparison"] = compare_reports(reference, report)
        _write_json(args.report, report)
        print(json.dumps({key: report[key] for key in ("device", "search_seconds", "comparison") if key in report},
                         indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
