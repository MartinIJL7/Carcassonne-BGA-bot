from ..carcassonne_game_state import CarcassonneGameState
from ..game_statistics import GameStatistics
from ..objects.actions.action import Action
from ..objects.actions.meeple_action import MeepleAction
from ..objects.actions.pass_action import PassAction
from ..objects.actions.tile_action import TileAction
from ..objects.game_phase import GamePhase
from ..objects.meeple_position import MeeplePosition
from ..objects.meeple_type import MeepleType
from ..utils.points_collector import PointsCollector
from ..utils.river_rotation_util import RiverRotationUtil


class StateUpdater:

    @staticmethod
    def next_player(game_state: CarcassonneGameState) -> CarcassonneGameState:
        game_state.phase = GamePhase.TILES
        for _ in range(game_state.players):
            game_state.current_player = (game_state.current_player + 1) % game_state.players
            if game_state.next_tile is not None:
                break
        return game_state

    @staticmethod
    def play_tile(game_state: CarcassonneGameState, tile_action: TileAction) -> CarcassonneGameState:
        game_state.board[tile_action.coordinate.row][tile_action.coordinate.column] = tile_action.tile
        game_state.next_tile = None
        game_state.phase = GamePhase.MEEPLES
        game_state.last_river_rotation = RiverRotationUtil.get_river_rotation(game_state=game_state,
                                                                              tile=tile_action.tile)
        game_state.last_tile_action = tile_action
        return game_state

    @staticmethod
    def play_meeple(game_state: CarcassonneGameState, meeple_action: MeepleAction,
                    *, statistics: GameStatistics | None = None) -> CarcassonneGameState:
        if not meeple_action.remove:
            game_state.placed_meeples[game_state.current_player].append(
                MeeplePosition(meeple_type=meeple_action.meeple_type,
                               coordinate_with_side=meeple_action.coordinate_with_side))
            if statistics is not None:
                statistics.meeples_placed[game_state.current_player] += 1
        else:
            game_state.placed_meeples[game_state.current_player].remove(
                MeeplePosition(meeple_type=meeple_action.meeple_type,
                               coordinate_with_side=meeple_action.coordinate_with_side))

        if meeple_action.meeple_type == MeepleType.NORMAL or meeple_action.meeple_type == MeepleType.FARMER:
            game_state.meeples[game_state.current_player] += 1 if meeple_action.remove else -1
        elif meeple_action.meeple_type == MeepleType.ABBOT:
            if meeple_action.remove:
                points = PointsCollector.chapel_or_flowers_points(game_state=game_state,
                                                                  coordinate=meeple_action.coordinate_with_side.coordinate)
                PointsCollector.award_points(game_state, game_state.current_player, points, "monasteries", statistics)
            game_state.abbots[game_state.current_player] += 1 if meeple_action.remove else -1
        elif meeple_action.meeple_type == MeepleType.BIG or meeple_action.meeple_type == MeepleType.BIG_FARMER:
            game_state.big_meeples[game_state.current_player] += 1 if meeple_action.remove else -1

        return game_state

    @staticmethod
    def remove_meeples_and_update_score(game_state: CarcassonneGameState, *,
                                        statistics: GameStatistics | None = None) -> CarcassonneGameState:
        if game_state.last_tile_action is not None and game_state.last_tile_action.tile is not None:
            PointsCollector.remove_meeples_and_collect_points(game_state=game_state,
                                                              coordinate=game_state.last_tile_action.coordinate,
                                                              statistics=statistics)
        return game_state

    @classmethod
    def apply_action(cls, game_state: CarcassonneGameState, action: Action, *,
                     statistics: GameStatistics | None = None) -> CarcassonneGameState:
        # Optimization here: board is not deep copied. Only the modified row is copied.
        new_game_state: CarcassonneGameState = game_state.simple_copy()

        if isinstance(action, TileAction):
            # Shallow copy other rows and deep copy the modified row
            new_game_state.board = new_game_state.board[:]
            new_game_state.board[action.coordinate.row] = new_game_state.board[action.coordinate.row][:]
            cls.play_tile(game_state=new_game_state, tile_action=action)
        elif isinstance(action, MeepleAction):
            cls.play_meeple(game_state=new_game_state, meeple_action=action, statistics=statistics)
        elif isinstance(action, PassAction):
            if game_state.phase == GamePhase.TILES:
                # The active tile was visible to both players before it was discarded.
                if new_game_state.next_tile is not None:
                    new_game_state.discarded_tiles.append(new_game_state.next_tile.description)
                new_game_state.last_tile_action = None
                new_game_state.draw_tile(new_game_state.current_player)
                if new_game_state.next_tile is None:
                    cls.next_player(game_state=new_game_state)

        if game_state.phase == GamePhase.MEEPLES:
            cls.remove_meeples_and_update_score(game_state=new_game_state, statistics=statistics)
            new_game_state.draw_tile(new_game_state.current_player)
            cls.next_player(game_state=new_game_state)

        if new_game_state.is_terminated():
            PointsCollector.count_final_scores(game_state=new_game_state, statistics=statistics)

        return new_game_state
