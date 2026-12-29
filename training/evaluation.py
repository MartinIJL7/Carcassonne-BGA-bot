"""Compare a checkpoint with another checkpoint or a seeded random player."""

from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, CancelledError, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from random import Random
import signal
from typing import TYPE_CHECKING

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.carcassonne_game_state import action_to_json
from carcassonne.game_statistics import GameStatistics
from carcassonne.objects.actions.action import Action
from carcassonne.objects.actions.tile_action import TileAction

from .device import configure_device
from .model import PolicyValueModel
from .search import MonteCarloSearch, SearchConfig
from .self_play import _drain_progress

if TYPE_CHECKING:
    from .model import PolicyValueModel


@dataclass(frozen=True)
class EvaluationGame:
    pair: int
    deal_seed: int
    candidate_seat: int
    first_player: int
    scores: tuple[int, int]
    winner: int

    @property
    def candidate_won(self) -> bool:
        return self.winner == self.candidate_seat

    @property
    def score_difference(self) -> int:
        return self.scores[self.candidate_seat] - self.scores[1 - self.candidate_seat]


def _choose_action(search: MonteCarloSearch | None, observation: dict,
                   actions: Sequence[Action], rng: Random) -> Action:
    if len(actions) == 1:
        return actions[0]
    if search is None:
        return rng.choice(actions)
    result = search.search(observation, actions, rng, explore=False)
    most_visited = max(result.visits.values())
    return rng.choice([action for action in actions if result.visits[action] == most_visited])


def _play_match(*, pair: int, deal_seed: int, candidate_seat: int, candidate: MonteCarloSearch,
                opponent: MonteCarloSearch | None, candidate_seed: int, opponent_seed: int,
                on_progress=None, cancelled=None, replays=None) -> EvaluationGame:
    game = CarcassonneGame(seed=deal_seed)
    candidate_rng, opponent_rng = Random(candidate_seed), Random(opponent_seed)
    statistics = GameStatistics(2)
    moves = []
    total = len(game.state.deck) + sum(tile is not None for tile in game.state.held_tiles)
    resolved = 0
    if on_progress:
        on_progress(0, total)
    while not game.is_finished():
        if cancelled is not None and cancelled():
            raise CancelledError()
        player = game.get_current_player()
        observation = game.get_observation(player)
        actions = game.get_possible_actions()
        if player == candidate_seat:
            move = _choose_action(candidate, observation, actions, candidate_rng)
        else:
            move = _choose_action(opponent, observation, actions, opponent_rng)
        game.step(player, move, statistics=statistics)
        entry = {"number": len(moves) + 1, "player": player, "phase": observation["phase"],
                 "action": action_to_json(move), "scores": tuple(game.state.scores)}
        if len(game.state.discarded_tiles) > len(observation["discarded_tiles"]):
            entry["discarded_tile"] = game.state.discarded_tiles[-1]
        moves.append(entry)
        if on_progress and not isinstance(move, TileAction):
            resolved += 1
            on_progress(resolved, total)
    if replays is not None:
        replays.append({"format_version": 1, "seed": deal_seed, "first_player": game.state.first_player,
                        "scores": tuple(game.state.scores), "winner": game.get_winner(),
                        "summary": statistics.summary(game.state.scores, game.get_winner()), "moves": moves,
                        "pair": pair, "candidate_seat": candidate_seat})
    return EvaluationGame(pair, deal_seed, candidate_seat, game.state.first_player,
                          tuple(game.state.scores), game.get_winner())


def _summary(games: Sequence[EvaluationGame]) -> dict:
    wins = sum(game.candidate_won for game in games)
    count = len(games)
    return {"games": count, "wins": wins, "losses": count - wins, "win_rate": wins / count,
            "average_score_difference": sum(game.score_difference for game in games) / count}


def _init_worker(candidate_path, opponent_path, config, messages, stopped):
    global _candidate, _opponent, _messages, _stopped
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    configure_device("cpu", threads=3)
    _candidate = MonteCarloSearch(config, model=PolicyValueModel.load(candidate_path))
    _opponent = (MonteCarloSearch(config, model=PolicyValueModel.load(opponent_path))
                 if opponent_path is not None else None)
    _messages, _stopped = messages, stopped


def _worker_match(number, job):
    replays = []
    def report(resolved, total):
        _messages.put((number, resolved, total))
    game = _play_match(**job, candidate=_candidate, opponent=_opponent,
                       on_progress=report if _messages is not None else None,
                       cancelled=_stopped.is_set, replays=replays)
    return game, replays[0]


def evaluate(candidate: "PolicyValueModel", opponent: "PolicyValueModel | None" = None, *, pairs: int,
             seed: int, search_config: SearchConfig = SearchConfig(), progress=None, workers=None,
             candidate_path: Path | None = None, opponent_path: Path | None = None, replays=None) -> dict:
    """Use each starting shuffle twice, switching the candidate's seat in the second game."""
    if pairs < 1:
        raise ValueError("Evaluation requires at least one pair of games.")
    candidate_search = MonteCarloSearch(search_config, model=candidate)
    opponent_search = MonteCarloSearch(search_config, model=opponent) if opponent is not None else None
    master = Random(seed)
    jobs = []
    for pair in range(1, pairs + 1):
        # Give each agent the same independent random stream in both seats of a pair.
        deal_seed, candidate_seed, opponent_seed = (master.getrandbits(64) for _ in range(3))
        for seat in (0, 1):
            jobs.append(dict(pair=pair, deal_seed=deal_seed, candidate_seat=seat,
                             candidate_seed=candidate_seed, opponent_seed=opponent_seed))
    if workers is None:
        games = []
        for number, job in enumerate(jobs, 1):
            callback = partial(progress.game, number) if progress is not None else None
            games.append(_play_match(**job, candidate=candidate_search, opponent=opponent_search,
                                     on_progress=callback, replays=replays))
    else:
        if workers < 1 or candidate_path is None or (opponent is not None and opponent_path is None):
            raise ValueError("Parallel evaluation requires positive workers and checkpoint paths.")
        context = get_context("spawn")
        stopped = context.Event()
        messages = context.Queue() if progress is not None else None
        results = {}
        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=context,
                                     initializer=_init_worker,
                                     initargs=(candidate_path, opponent_path, search_config, messages, stopped)) as pool:
                pending = {}
                try:
                    pending = {pool.submit(_worker_match, number, job): number
                               for number, job in enumerate(jobs, 1)}
                    while pending:
                        completed, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                        if progress is not None:
                            _drain_progress(messages, progress)
                        for future in completed:
                            results[pending.pop(future)] = future.result()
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
        games = [results[number][0] for number in range(1, len(jobs) + 1)]
        if replays is not None:
            replays.extend(results[number][1] for number in range(1, len(jobs) + 1))
    return {
        "seed": seed, "pairs": pairs, "search": asdict(search_config),
        "opponent": "checkpoint" if opponent is not None else "random",
        "overall": _summary(games),
        "by_seat": {
            "first": _summary([game for game in games if game.candidate_seat == game.first_player]),
            "second": _summary([game for game in games if game.candidate_seat != game.first_player]),
        },
        "games": [dict(asdict(game), candidate_won=game.candidate_won,
                       score_difference=game.score_difference) for game in games],
    }
