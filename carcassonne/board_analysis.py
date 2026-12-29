"""Public board statistics and previews that never simulate a hidden draw."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property, lru_cache
from types import MappingProxyType

from .carcassonne_game_state import CarcassonneGameState
from .objects.actions.action import Action
from .objects.actions.meeple_action import MeepleAction
from .objects.actions.pass_action import PassAction
from .objects.actions.tile_action import TileAction
from .objects.coordinate import Coordinate
from .objects.coordinate_with_side import CoordinateWithSide
from .objects.farm import Farm
from .objects.farmer_connection_with_coordinate import FarmerConnectionWithCoordinate
from .objects.game_phase import GamePhase
from .objects.meeple_type import MeepleType
from .objects.terrain_type import TerrainType
from .tile_inventory import Availability, TILE_TYPES, TileInventory
from .tile_sets.base_deck import base_tiles
from .tile_sets.supplementary_rules import SupplementaryRule
from .utils.action_util import ActionUtil
from .utils.city_util import CityUtil
from .utils.farm_util import FarmUtil
from .utils.points_collector import FARM_POINTS_PER_CITY, PointsCollector
from .utils.state_updater import StateUpdater
from .utils.tile_fitter import TileFitter


Square = tuple[int, int]
Scores = tuple[int, int]
NEIGHBORS = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class TileFit:
    rotations: tuple[int, ...]
    availability: Availability


@dataclass(frozen=True)
class SquareFit:
    rotations: Mapping[str, tuple[int, ...]]
    inventory: TileInventory

    @cached_property
    def matches(self) -> Mapping[str, TileFit]:
        """Available types with their fitting rotations, copy counts and draw odds."""
        return MappingProxyType({name: TileFit(turns, self.inventory.by_type[name].availability)
                                 for name, turns in self.rotations.items()
                                 if self.inventory.by_type[name].availability.remaining[1] > 0})

    @cached_property
    def availability(self) -> Availability:
        return self.inventory.availability(self.rotations.keys())

    def odds_after_draws(self, draws: int) -> tuple[float, float]:
        return self.inventory.availability(self.rotations.keys(), draws=draws).future_draws


@dataclass(frozen=True, order=True)
class FieldSection:
    square: Square
    positions: tuple[int, ...]
    edges: tuple[int, ...]


@dataclass(frozen=True)
class FieldStats:
    sections: tuple[FieldSection, ...]
    farmers: tuple[int, int]
    controllers: tuple[int, ...]
    completed_cities: int
    unfinished_cities: int
    points: int

    @property
    def claimed(self) -> bool:
        return bool(self.controllers)

    @property
    def awarded_points(self) -> Scores:
        return (self.points if 0 in self.controllers else 0, self.points if 1 in self.controllers else 0)


@lru_cache(maxsize=128)
def _tile(name: str, turns: int):
    return base_tiles[name].turn(turns)


@lru_cache(maxsize=8192)
def _fit_rotations(neighbors: tuple) -> Mapping[str, tuple[int, ...]]:
    neighbors = tuple(_tile(*tile) if tile is not None else None for tile in neighbors)
    result = {}
    for name in TILE_TYPES:
        rotations = tuple(turn for turn in range(4) if TileFitter.fits(_tile(name, turn), *neighbors))
        if rotations:
            result[name] = rotations
    return MappingProxyType(result)


def _connected_farms(state: CarcassonneGameState, remaining: set[FarmerConnectionWithCoordinate]) -> tuple[Farm, ...]:
    farms = []
    while remaining:
        farm = FarmUtil.find_farm(state, next(iter(remaining)))
        remaining.difference_update(farm.farmer_connections_with_coordinate)
        farms.append(farm)
    return tuple(farms)


class PositionAnalysis:
    """Current board or hypothetical placements, with exact public geometry and scoring."""

    def __init__(self, state, tiles: dict, evidence: dict, geometry: dict | None = None,
                 farms: tuple[Farm, ...] | None = None):
        self._state = state
        self.tiles = MappingProxyType(tiles)
        self._evidence = evidence
        self.player = evidence["player"]
        self.inventory = TileInventory(evidence, (tile.description for tile in self.tiles.values()))
        self._height, self._width = len(state.board), len(state.board[0])
        self._geometry = geometry
        self._known_farms = farms

    def _frontier_geometry(self) -> dict:
        if self._geometry is None:
            frontier = {neighbor for square in self.tiles for neighbor in self._neighbors(square)
                        if neighbor not in self.tiles}
            self._geometry = {square: self._rotations_at(square) for square in sorted(frontier)}
        return self._geometry

    def _neighbors(self, square: Square):
        row, column = square
        return ((row + dr, column + dc) for dr, dc in NEIGHBORS
                if 0 <= row + dr < self._height and 0 <= column + dc < self._width)

    def _rotations_at(self, square: Square):
        row, column = square
        neighbors = tuple(self.tiles.get((row + dr, column + dc)) for dr, dc in NEIGHBORS)
        return _fit_rotations(tuple((tile.description, tile.turns) if tile is not None else None for tile in neighbors))

    @cached_property
    def fits(self) -> Mapping[Square, SquareFit]:
        """All empty squares adjacent to the board. Other squares have zero fits."""
        return MappingProxyType({square: SquareFit(rotations, self.inventory)
                                 for square, rotations in self._frontier_geometry().items()})

    def fit_at(self, square: Square) -> SquareFit | None:
        """Look up fitting tiles for one frontier square."""
        rotations = self._frontier_geometry().get(square)
        return SquareFit(rotations, self.inventory) if rotations is not None else None

    @cached_property
    def _farms(self) -> tuple[Farm, ...]:
        if self._known_farms is not None:
            return self._known_farms
        sections = {FarmerConnectionWithCoordinate(field, Coordinate(*square))
                    for square, tile in self.tiles.items() for field in tile.farms}
        return _connected_farms(self._state, sections)

    def _farms_after_placement(self, preview: CarcassonneGameState, square: Square) -> tuple[Farm, ...]:
        # A new tile can only join a field through a neighboring section.
        neighboring = set(self._neighbors(square))
        placed = preview.get_tile(*square)
        changed = {FarmerConnectionWithCoordinate(field, Coordinate(*square)) for field in placed.farms}
        unchanged = []
        for farm in self._farms:
            members = farm.farmer_connections_with_coordinate
            if any((member.coordinate.row, member.coordinate.column) in neighboring for member in members):
                changed.update(members)
            else:
                unchanged.append(farm)
        return (*unchanged, *_connected_farms(preview, changed))

    @cached_property
    def fields(self) -> tuple[FieldStats, ...]:
        state = self._state
        cities_by_side = {}
        result = []
        # City completion can change the value of even a distant, unchanged field.
        for farm in self._farms:
            sections = []
            cities = set()
            for member in farm.farmer_connections_with_coordinate:
                coordinate, field = member.coordinate, member.farmer_connection
                sections.append(FieldSection((coordinate.row, coordinate.column), tuple(sorted(field.farmer_positions)),
                                             tuple(sorted(field.tile_connections))))
                for side in field.city_sides:
                    if self.tiles[coordinate.row, coordinate.column].get_type(side) != TerrainType.CITY:
                        continue
                    position = CoordinateWithSide(coordinate, side)
                    if position not in cities_by_side:
                        city = CityUtil.find_city(state, position)
                        cities_by_side.update(dict.fromkeys(city.city_positions, city))
                    cities.add(cities_by_side[position])
            counts = PointsCollector.get_meeple_counts_per_player(FarmUtil.find_meeples(state, farm))
            completed = sum(city.finished for city in cities)
            result.append(FieldStats(tuple(sorted(sections)), tuple(counts),
                                     tuple(PointsCollector.get_winning_players(counts)),
                                     completed, len(cities) - completed, FARM_POINTS_PER_CITY * completed))
        return tuple(sorted(result, key=lambda field: field.sections))

    def _settle_meeples(self, action: Action) -> CarcassonneGameState:
        state = self._state.simple_copy()
        if isinstance(action, MeepleAction):
            StateUpdater.play_meeple(state, action)
        if state.phase == GamePhase.MEEPLES:
            StateUpdater.remove_meeples_and_update_score(state)
            state.phase = GamePhase.TILES
        return state

    @cached_property
    def projected_scores(self) -> Scores:
        """End now with the meeples already on the board, including pending scores."""
        state = self._settle_meeples(PassAction())
        # The field list already has the points for every farmer. Score the other meeples once.
        state.placed_meeples = [[meeple for meeple in pieces if meeple.meeple_type != MeepleType.FARMER]
                                for pieces in state.placed_meeples]
        PointsCollector.count_final_scores(state)
        return tuple(score + sum(field.points for field in self.fields if player in field.controllers)
                     for player, score in enumerate(state.scores))

    @cached_property
    def _meeple_actions(self) -> tuple[Action, ...]:
        if self._state.phase != GamePhase.MEEPLES or self.player != self._state.current_player:
            return ()
        return tuple(ActionUtil.get_possible_actions(self._state))

    def after_meeple(self, action: Action) -> "PositionAnalysis":
        if action not in self._meeple_actions:
            raise ValueError("A meeple preview requires a legal meeple choice by the observer.")
        return PositionAnalysis(self._settle_meeples(action), dict(self.tiles), self._evidence, self._geometry, self._farms)

    @cached_property
    def meeple_projections(self) -> Mapping[Action, Scores]:
        return MappingProxyType({action: self.after_meeple(action).projected_scores for action in self._meeple_actions})

    def preview(self, action: TileAction) -> "PositionAnalysis":
        """Stage a legal placement of the observer's own tile, before drawing or scoring."""
        if not isinstance(action, TileAction):
            raise ValueError("A placement preview requires a tile action.")
        state = self._state
        held = self._evidence["held_tile"]
        square = action.coordinate.row, action.coordinate.column
        turns = action.tile_rotations
        if (state.phase != GamePhase.TILES or self.player != state.current_player or held is None
                or action.tile.description != held["description"] or action.tile.turns != turns
                or turns not in self._frontier_geometry().get(square, {}).get(held["description"], ())):
            raise ValueError("A placement preview requires a legal placement of the observer's tile.")

        placed = base_tiles[held["description"]].turn(turns)
        preview = state.simple_copy()
        row, column = square
        preview.board = state.board.copy()
        preview.board[row] = state.board[row].copy()
        StateUpdater.play_tile(preview, TileAction(placed, Coordinate(row, column), turns))
        hands = list(self.inventory.hand_sizes)
        hands[self.player] = 0
        evidence = {**self._evidence, "held_tile": None, "hand_sizes": hands}
        tiles = {**self.tiles, square: placed}
        geometry = self._frontier_geometry().copy()
        geometry.pop(square)
        analysis = PositionAnalysis(preview, tiles, evidence, geometry, self._farms_after_placement(preview, square))
        for neighbor in self._neighbors(square):
            if neighbor not in tiles:
                geometry[neighbor] = analysis._rotations_at(neighbor)
        return analysis


def analyze_position(observation: dict) -> PositionAnalysis:
    """Build from the public observation schema. Hidden state has no input path."""
    if observation["players"] != 2 or observation["supplementary_rules"] != [SupplementaryRule.FARMERS.value]:
        raise ValueError("Board analysis requires two-player base Carcassonne with farmers.")
    viewer, active = observation["player"], observation["current_player"]
    if viewer not in (0, 1):
        raise ValueError("Board analysis requires a player observation.")
    visible = [None, None]
    if observation["held_tile"] is not None:
        visible[viewer] = observation["held_tile"].copy()
    if viewer != active and observation.get("opponent_tile") is not None:
        visible[active] = observation["opponent_tile"].copy()
    evidence = {"current_player": active, "player": viewer, "pile_size": observation["pile_size"],
                "hand_sizes": tuple(observation["hand_sizes"]), "held_tile": visible[viewer],
                "opponent_tile": visible[1 - viewer], "discarded_tiles": tuple(observation.get("discarded_tiles", ()))}
    # Geometry and scoring reuse engine state helpers, with a deck-free snapshot.
    state = CarcassonneGameState.from_json({**observation, "deck": [], "held_tiles": visible})
    tiles = {(row, column): tile for row, board_row in enumerate(state.board)
             for column, tile in enumerate(board_row) if tile is not None}
    return PositionAnalysis(state, tiles, evidence)
