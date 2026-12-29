"""Encode a decision using only the acting player's observation and legal actions."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np

from carcassonne.board_analysis import NEIGHBORS, FieldStats, SquareFit, analyze_position
from carcassonne.objects.actions.action import Action
from carcassonne.objects.actions.meeple_action import MeepleAction
from carcassonne.objects.actions.pass_action import PassAction
from carcassonne.objects.actions.tile_action import TileAction
from carcassonne.objects.game_phase import GamePhase
from carcassonne.objects.meeple_type import MeepleType
from carcassonne.objects.side import Side
from carcassonne.objects.terrain_type import TerrainType
from carcassonne.tile_inventory import TILE_TYPES, TOTAL_TILES
from carcassonne.tile_sets.base_deck import base_tiles


TILE_IDS = {name: index for index, name in enumerate(TILE_TYPES)}
EDGES = (Side.TOP, Side.RIGHT, Side.BOTTOM, Side.LEFT)
EDGE_TERRAINS = (TerrainType.CITY, TerrainType.ROAD, TerrainType.GRASS)
POSITIONS = Side.CENTER + 1
FIELD_EDGES = 8
MEEPLE_TYPES = (MeepleType.NORMAL, MeepleType.FARMER)
STARTING_PILE_SIZE = TOTAL_TILES - 3

TILE_FEATURES = len(TILE_IDS) + 4 + len(EDGES) * len(EDGE_TERRAINS) + 2 + POSITIONS**2 + FIELD_EDGES**2
FIT_FEATURES = 1 + 4 * len(TILE_IDS) + 8
FIELD_FEATURES = 8
FIELD_TOKEN_FEATURES = 1 + FIELD_FEATURES + 4
BASE_BOARD_FEATURES = 3 + TILE_FEATURES + 2 * len(MEEPLE_TYPES) * POSITIONS
# Occupied, frontier, last placement, tile geometry, and meeples by owner, type and position.
BOARD_FEATURES = BASE_BOARD_FEATURES + FIT_FEATURES + POSITIONS * FIELD_FEATURES
# Held tile geometry, phase, pile size, both hand sizes, scores and meeple inventories.
GAME_FEATURES = TILE_FEATURES + 8 + 14 * len(TILE_IDS) + 7
# A padded action is always zero. The first three entries mark placement, meeple and pass.
ACTION_KINDS = 3
ACTION_GEOMETRY = ACTION_KINDS + len(MEEPLE_TYPES) + POSITIONS + TILE_FEATURES
PREVIEW_OFFSETS = ((0, 0), *NEIGHBORS)
ACTION_FEATURES = ACTION_GEOMETRY + 2 + len(PREVIEW_OFFSETS) * FIT_FEATURES


@dataclass(frozen=True)
class EncodedPosition:
    board: np.ndarray
    game: np.ndarray
    actions: tuple[Action, ...]
    action_squares: np.ndarray
    action_features: np.ndarray
    action_fields: tuple[np.ndarray, ...]


@cache
def _tile_features(description: str, turns: int) -> np.ndarray:
    turns %= 4
    tile = base_tiles[description].turn(turns)
    identity = np.zeros(len(TILE_IDS) + 4, dtype=np.float32)
    identity[TILE_IDS[description]] = 1
    identity[len(TILE_IDS) + turns] = 1
    edges = [tile.get_type(side) for side in EDGES]
    terrain = [edge == kind for edge in edges for kind in EDGE_TERRAINS]

    connections = np.zeros((POSITIONS, POSITIONS), dtype=np.float32)
    for road in tile.road:
        connections[road.a, road.b] = 1
        connections[road.b, road.a] = 1
    for city in tile.city:
        connections[np.ix_(city, city)] = 1
    fields = np.zeros((FIELD_EDGES, FIELD_EDGES), dtype=np.float32)
    for field in tile.farms:
        sides = field.tile_connections
        fields[np.ix_(sides, sides)] = 1

    return np.concatenate(
        (identity, terrain, (tile.shield, tile.chapel), connections.ravel(), fields.ravel()),
        dtype=np.float32,
    )


def _encode_fit(features: np.ndarray, fit: SquareFit) -> None:
    features[0] = 1
    for name, rotations in fit.rotations.items():
        for turn in rotations:
            features[1 + 4 * TILE_IDS[name] + turn] = 1
    availability = fit.availability
    features[-8:] = [*(count / TOTAL_TILES for count in (*availability.unseen, *availability.pile)),
                     *availability.next_draw, *availability.future_draws]


def _field_features(field: FieldStats, players: tuple[int, int]) -> list[float]:
    return [*(field.farmers[player] / 7 for player in players),
            *(player in field.controllers for player in players),
            field.completed_cities / TOTAL_TILES, field.unfinished_cities / TOTAL_TILES,
            field.points / 100, len(field.sections) / TOTAL_TILES]


def _field_tokens(fields: tuple[FieldStats, ...], players: tuple[int, int], top: int, left: int) -> np.ndarray:
    tokens = np.empty((len(fields), FIELD_TOKEN_FEATURES), dtype=np.float32)
    for index, field in enumerate(fields):
        rows, columns = zip(*(section.square for section in field.sections))
        tokens[index] = [1, *_field_features(field, players),
                         (min(rows) - top) / TOTAL_TILES, (min(columns) - left) / TOTAL_TILES,
                         (max(rows) - top) / TOTAL_TILES, (max(columns) - left) / TOTAL_TILES]
    return tokens


def encode_position(observation: dict, legal_actions: Sequence[Action]) -> EncodedPosition:
    """Encode ``get_observation(active_player)`` and its matching legal action list."""
    player = observation["player"]
    if player != observation["current_player"]:
        raise ValueError("Encoding a decision requires the acting player's observation.")
    actions = tuple(legal_actions)
    if not actions or len(set(actions)) != len(actions):
        raise ValueError("A decision requires a nonempty list of distinct legal actions.")

    analysis = analyze_position(observation)
    tiles, frontier = analysis.tiles, analysis.fits
    rows, columns = zip(*(tiles.keys() | frontier.keys()))
    top, left = min(rows), min(columns)
    board = np.zeros((max(rows) - top + 1, max(columns) - left + 1, BOARD_FEATURES), dtype=np.float32)
    for (row, column), tile in tiles.items():
        board[row - top, column - left, 0] = 1
        board[row - top, column - left, 3:3 + TILE_FEATURES] = _tile_features(tile.description, tile.turns)
    for (row, column), fit in frontier.items():
        board[row - top, column - left, 1] = 1
        _encode_fit(board[row - top, column - left, BASE_BOARD_FEATURES:BASE_BOARD_FEATURES + FIT_FEATURES], fit)
    last_tile_action = observation["last_tile_action"]
    if last_tile_action is not None:
        row, column = last_tile_action[1]
        board[row - top, column - left, 2] = 1

    players = (player, 1 - player)
    for owner_index, owner in enumerate(players):
        for meeple_type, ((row, column), side) in observation["placed_meeples"][owner]:
            type_index = MEEPLE_TYPES.index(meeple_type)
            channel = 3 + TILE_FEATURES + (owner_index * len(MEEPLE_TYPES) + type_index) * POSITIONS + side
            board[row - top, column - left, channel] = 1
    field_start = BASE_BOARD_FEATURES + FIT_FEATURES
    for field in analysis.fields:
        features = _field_features(field, players)
        for section in field.sections:
            row, column = section.square
            for side in section.positions:
                offset = field_start + side * FIELD_FEATURES
                board[row - top, column - left, offset:offset + FIELD_FEATURES] = features

    meeple_phase = observation["phase"] == GamePhase.MEEPLES.value
    game = np.zeros(GAME_FEATURES, dtype=np.float32)
    held_tile = observation["held_tile"]
    if held_tile is not None:
        game[:TILE_FEATURES] = _tile_features(held_tile["description"], held_tile["turns"])
    game[TILE_FEATURES:TILE_FEATURES + 8] = [
        meeple_phase,
        observation["pile_size"] / STARTING_PILE_SIZE,
        *(observation["hand_sizes"][owner] for owner in players),
        *(observation["scores"][owner] / 100 for owner in players),
        *(observation["meeples"][owner] / 7 for owner in players),
    ]
    inventory = analysis.inventory
    offset = TILE_FEATURES + 8
    for tile in inventory.by_type.values():
        available = tile.availability
        counts = (tile.on_board, tile.not_placed, tile.known_discarded, tile.visible_in_hand,
                  *available.remaining, *available.unseen, *available.pile)
        game[offset:offset + 14] = [*(count / TOTAL_TILES for count in counts),
                                   *available.next_draw, *available.future_draws]
        offset += 14
    game[offset:] = [inventory.board_count / TOTAL_TILES, inventory.remaining_count / TOTAL_TILES,
                     inventory.unknown_discards / TOTAL_TILES, inventory.scheduled_draws / TOTAL_TILES,
                     *(analysis.projected_scores[owner] / 100 for owner in players),
                     player != observation.get("first_player", 0)]

    action_squares = np.zeros((len(actions), 2), dtype=np.int32)
    action_features = np.zeros((len(actions), ACTION_FEATURES), dtype=np.float32)
    action_fields = []
    for index, action in enumerate(actions):
        features = action_features[index]
        preview = analysis
        if isinstance(action, TileAction) and not meeple_phase:
            row, column = action.coordinate.row, action.coordinate.column
            if (row, column) not in frontier:
                raise ValueError("A tile action must be on the board frontier.")
            action_squares[index] = row - top, column - left
            features[0] = 1
            features[ACTION_GEOMETRY - TILE_FEATURES:ACTION_GEOMETRY] = _tile_features(
                action.tile.description, action.tile.turns
            )
            preview = analysis.preview(action)
            offset = ACTION_GEOMETRY + 2
            for dr, dc in PREVIEW_OFFSETS:
                fit = preview.fits.get((row + dr, column + dc))
                if fit is not None:
                    _encode_fit(features[offset:offset + FIT_FEATURES], fit)
                offset += FIT_FEATURES
        elif isinstance(action, MeepleAction) and meeple_phase and not action.remove:
            position = action.coordinate_with_side
            action_squares[index] = position.coordinate.row - top, position.coordinate.column - left
            features[1] = 1
            features[ACTION_KINDS + MEEPLE_TYPES.index(action.meeple_type)] = 1
            features[ACTION_KINDS + len(MEEPLE_TYPES) + position.side] = 1
            preview = analysis.after_meeple(action)
        elif isinstance(action, PassAction):
            features[2] = 1
        else:
            raise ValueError(f"Unsupported action for this base-game phase: {action}")
        features[ACTION_GEOMETRY:ACTION_GEOMETRY + 2] = [preview.projected_scores[owner] / 100 for owner in players]
        action_fields.append(_field_tokens(preview.fields, players, top, left))

    return EncodedPosition(board, game, actions, action_squares, action_features, tuple(action_fields))
