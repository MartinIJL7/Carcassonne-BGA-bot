from collections.abc import Sequence
from random import Random

from .carcassonne_game_state import CarcassonneGameState
from .game_statistics import GameStatistics
from .objects.actions.action import Action
from .objects.coordinate import Coordinate
from .tile_sets.base_deck import base_tile_counts, base_tiles
from .tile_sets.supplementary_rules import SupplementaryRule
from .tile_sets.tile_sets import TileSet
from .utils.action_util import ActionUtil
from .utils.state_updater import StateUpdater


def winner_from_scores(scores: Sequence[int], *, first_player: int = 0) -> int:
    """BGA breaks equal final scores in favor of the player who started second."""
    if len(scores) != 2 or first_player not in (0, 1):
        raise ValueError("A winner requires two scores and a valid first player.")
    return max(range(2), key=lambda player: (scores[player], player != first_player))


class CarcassonneGame:
    """Two-player base Carcassonne with farmers."""

    def __init__(self, *, seed: int | None = None):
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None) -> None:
        # A chain of every drawable tile can extend one square per tile.
        radius = sum(base_tile_counts.values()) - 1
        side_length = 2 * radius + 1
        self.state = CarcassonneGameState(
            tile_sets=[TileSet.BASE],
            supplementary_rules=[SupplementaryRule.FARMERS],
            players=2,
            board_size=(side_length, side_length),
            starting_position=Coordinate(radius, radius),
            starting_tile=base_tiles["city_top_straight_road"],
            rng=Random(seed),
        )

    def get_current_player(self) -> int:
        return self.state.current_player

    def is_finished(self) -> bool:
        return self.state.is_terminated()

    def get_winner(self) -> int:
        if not self.is_finished():
            raise ValueError("A winner is available after final scoring.")
        return winner_from_scores(self.state.scores, first_player=self.state.first_player)

    def get_observation(self, player: int) -> dict:
        return self.state.observation(player)

    def get_possible_actions(self) -> list[Action]:
        if self.is_finished():
            return []
        return ActionUtil.get_possible_actions(self.state)

    def step(self, player: int, action: Action, *, statistics: GameStatistics | None = None) -> None:
        if player != self.get_current_player():
            raise ValueError("Only the active player can act.")
        for legal_action in self.get_possible_actions():
            if legal_action == action:
                self.state = StateUpdater.apply_action(self.state, legal_action, statistics=statistics)
                return
        raise ValueError("Action is illegal in the current position.")
