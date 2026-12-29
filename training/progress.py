"""Terminal progress for self-play training."""

import sys
from typing import TextIO

from carcassonne.tile_sets.base_deck import base_tile_counts


TILES_PER_GAME = sum(base_tile_counts.values()) - 1
BAR_WIDTH = 10


class TrainingProgress:
    def __init__(self, iteration: int, total_iterations: int, games: int, updates: int,
                 *, stream: TextIO | None = None):
        self.iteration = iteration
        self.total_iterations = total_iterations
        self.games = games
        self.updates = updates
        self.game_units = games * TILES_PER_GAME
        self.resolved_by_game = [0.0] * games
        self.iteration_units = self.game_units + updates + 1  # Include saving the checkpoint.
        self.stream = sys.stdout if stream is None else stream
        self.interactive = self.stream.isatty()
        self.line_width = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.line_width:
            print(file=self.stream, flush=True)
            self.line_width = 0

    def _show(self, status: str, units: int | float, *, milestone: bool = True, finish: bool = False) -> None:
        completed = (self.iteration - 1) * self.iteration_units + units
        overall = int(100 * completed / (self.total_iterations * self.iteration_units))
        line = f"Iteration {self.iteration}/{self.total_iterations} | {status} | Overall {overall}%"
        if self.interactive:
            print(f"\r{line:<{self.line_width}}", end="\n" if finish else "", file=self.stream, flush=True)
            self.line_width = 0 if finish else len(line)
        elif milestone:
            print(line, file=self.stream, flush=True)

    def game(self, number: int, resolved: int, total_tiles: int) -> None:
        percent = 100 * resolved // total_tiles
        filled = BAR_WIDTH * resolved // total_tiles
        bar = "#" * filled + "-" * (BAR_WIDTH - filled)
        self.resolved_by_game[number - 1] = resolved * TILES_PER_GAME / total_tiles
        units = sum(self.resolved_by_game)
        milestone = resolved == 0 or 4 * resolved // total_tiles > 4 * (resolved - 1) // total_tiles
        self._show(f"Game {number}/{self.games} [{bar}] {percent}%", units,
                   milestone=milestone, finish=resolved == total_tiles)

    def update(self, completed: int) -> None:
        self._show(f"Weight updates {completed}/{self.updates}", self.game_units + completed,
                   milestone=completed in (0, self.updates))

    def saving(self) -> None:
        self._show("Saving checkpoint", self.game_units + self.updates)

    def complete(self, status: str) -> None:
        self._show(status, self.iteration_units, finish=True)
