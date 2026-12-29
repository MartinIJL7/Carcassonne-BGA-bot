"""Compare a checkpoint with another checkpoint or a seeded random player."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from random import Random
from typing import TYPE_CHECKING

from carcassonne.carcassonne_game import CarcassonneGame
from carcassonne.objects.actions.action import Action

from .search import MonteCarloSearch, SearchConfig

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
                opponent: MonteCarloSearch | None, candidate_seed: int, opponent_seed: int) -> EvaluationGame:
    game = CarcassonneGame(seed=deal_seed)
    candidate_rng, opponent_rng = Random(candidate_seed), Random(opponent_seed)
    while not game.is_finished():
        player = game.get_current_player()
        observation = game.get_observation(player)
        actions = game.get_possible_actions()
        if player == candidate_seat:
            move = _choose_action(candidate, observation, actions, candidate_rng)
        else:
            move = _choose_action(opponent, observation, actions, opponent_rng)
        game.step(player, move)
    return EvaluationGame(pair, deal_seed, candidate_seat, game.state.first_player,
                          tuple(game.state.scores), game.get_winner())


def _summary(games: Sequence[EvaluationGame]) -> dict:
    wins = sum(game.candidate_won for game in games)
    count = len(games)
    return {"games": count, "wins": wins, "losses": count - wins, "win_rate": wins / count,
            "average_score_difference": sum(game.score_difference for game in games) / count}


def evaluate(candidate: "PolicyValueModel", opponent: "PolicyValueModel | None" = None, *, pairs: int,
             seed: int, search_config: SearchConfig = SearchConfig()) -> dict:
    """Use each starting shuffle twice, switching the candidate's seat in the second game."""
    if pairs < 1:
        raise ValueError("Evaluation requires at least one pair of games.")
    candidate_search = MonteCarloSearch(search_config, model=candidate)
    opponent_search = MonteCarloSearch(search_config, model=opponent) if opponent is not None else None
    master = Random(seed)
    games = []
    for pair in range(1, pairs + 1):
        # Give each agent the same independent random stream in both seats of a pair.
        deal_seed, candidate_seed, opponent_seed = (master.getrandbits(64) for _ in range(3))
        for seat in (0, 1):
            games.append(_play_match(pair=pair, deal_seed=deal_seed, candidate_seat=seat,
                                     candidate=candidate_search, opponent=opponent_search,
                                     candidate_seed=candidate_seed, opponent_seed=opponent_seed))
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
