from ..carcassonne_game_state import CarcassonneGameState
from ..objects.coordinate import Coordinate
from ..objects.playing_position import PlayingPosition
from ..objects.tile import Tile
from ..utils.tile_fitter import TileFitter


class TilePositionFinder:

    @staticmethod
    def possible_playing_positions(game_state: CarcassonneGameState, tile_to_play: Tile) -> [PlayingPosition]:
        board = game_state.board
        occupied = {(row, column) for row, tiles in enumerate(board)
                    for column, tile in enumerate(tiles) if tile is not None}
        if not occupied:
            return [PlayingPosition(coordinate=game_state.starting_position, turns=0)]

        height, width = len(board), len(board[0])
        frontier = {(row, column) for tile_row, tile_column in occupied
                    for row, column in ((tile_row - 1, tile_column), (tile_row + 1, tile_column),
                                        (tile_row, tile_column - 1), (tile_row, tile_column + 1))
                    if 0 <= row < height and 0 <= column < width and (row, column) not in occupied}
        playing_positions = []
        rotations = [tile_to_play.turn(turns) for turns in range(4)]

        # The search uses this order when it breaks ties between moves.
        for row, column in sorted(frontier):
            top = game_state.get_tile(row - 1, column)
            bottom = game_state.get_tile(row + 1, column)
            left = game_state.get_tile(row, column - 1)
            right = game_state.get_tile(row, column + 1)
            for tile_turns, tile in enumerate(rotations):
                if TileFitter.fits(tile, top=top, bottom=bottom, left=left, right=right, game_state=game_state):
                    playing_positions.append(PlayingPosition(Coordinate(row, column), tile_turns))

        return playing_positions
