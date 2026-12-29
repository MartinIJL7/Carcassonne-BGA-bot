"""Base-game tile accounting and draw odds from a player observation."""

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import comb
from random import Random
from types import MappingProxyType

from .tile_sets.base_deck import base_tile_counts


TILE_TYPES = tuple(sorted(base_tile_counts))
TOTAL_TILES = sum(base_tile_counts.values())
CountRange = tuple[int, int]
OddsRange = tuple[float, float]


@dataclass(frozen=True)
class Availability:
    remaining: CountRange
    unseen: CountRange
    pile: CountRange
    next_draw: OddsRange
    future_draws: OddsRange


@dataclass(frozen=True)
class TileCount:
    on_board: int
    not_placed: int
    known_discarded: int
    visible_in_hand: int
    availability: Availability


@lru_cache(maxsize=8192)
def _chance(total: int, matching: int, draws: int) -> float:
    if draws == 0 or matching == 0:
        return 0.0
    return 1 - comb(total - matching, draws) / comb(total, draws)


class TileInventory:
    """Keep exact board counts and bounds on live tiles when discards are unidentified."""

    def __init__(self, observation: dict, placed_types: Iterable[str]):
        self.pile_size = observation["pile_size"]
        self.hand_sizes = tuple(observation["hand_sizes"])
        self._on_board = Counter(placed_types)
        self.board_count = self._on_board.total()
        self._discards = Counter(name for name in observation.get("discarded_tiles", ()) if name is not None)
        self._visible = Counter(
            observation[key]["description"] for key in ("held_tile", "opponent_tile") if observation.get(key) is not None
        )
        self.remaining_count = self.pile_size + sum(self.hand_sizes)
        self.discard_count = TOTAL_TILES - self.board_count - self.remaining_count
        self.unknown_discards = self.discard_count - self._discards.total()
        self.hidden_in_hand = sum(self.hand_sizes) - self._visible.total()
        self.unseen_count = self.pile_size + self.hidden_in_hand
        first_draw = observation["player"] == observation["current_player"]
        # A fixed-board forecast with ordinary turns and no replacement draws.
        self.scheduled_draws = (self.pile_size + int(first_draw)) // 2
        self._unseen_candidates = {
            name: count - self._on_board[name] - self._discards[name] - self._visible[name]
            for name, count in base_tile_counts.items()
        }
        known_types = self._on_board.keys() | self._discards.keys() | self._visible.keys()
        if (known_types - base_tile_counts.keys() or self.pile_size < 0 or self.hidden_in_hand < 0
                or self.unknown_discards < 0 or min(self._unseen_candidates.values()) < 0):
            raise ValueError("Tile evidence is incompatible with the 72-tile base inventory.")

    def availability(self, types: Collection[str], *, draws: int | None = None) -> Availability:
        """Count a union of types once, with joint bounds for unidentified discards."""
        names = set(types)
        candidates = sum(self._unseen_candidates[name] for name in names)
        visible = sum(self._visible[name] for name in names)
        low = max(0, candidates - self.unknown_discards)
        high = min(candidates, self.unseen_count)
        draws = self.scheduled_draws if draws is None else draws
        if not 0 <= draws <= self.pile_size:
            raise ValueError("Draw count must be between zero and the pile size.")

        def odds(count: int) -> OddsRange:
            return _chance(self.unseen_count, low, count), _chance(self.unseen_count, high, count)

        return Availability(
            remaining=(low + visible, high + visible), unseen=(low, high),
            pile=(max(0, low - self.hidden_in_hand), min(high, self.pile_size)),
            next_draw=odds(min(1, self.pile_size)), future_draws=odds(draws),
        )

    def sample_unseen(self, rng: Random) -> list[str]:
        """Sample the live unseen tiles in shuffled order, including hidden hands."""
        sampled = [name for name in TILE_TYPES for _ in range(self._unseen_candidates[name])]
        rng.shuffle(sampled)
        return sampled[self.unknown_discards:]

    @cached_property
    def by_type(self) -> Mapping[str, TileCount]:
        return MappingProxyType({
            name: TileCount(self._on_board[name], base_tile_counts[name] - self._on_board[name],
                            self._discards[name], self._visible[name], self.availability((name,)))
            for name in TILE_TYPES
        })
