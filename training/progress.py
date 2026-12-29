"""Terminal progress for self-play training."""

import sys
from typing import TextIO

from carcassonne.tile_sets.base_deck import base_tile_counts


TILES_PER_GAME = sum(base_tile_counts.values()) - 1
BAR_WIDTH = 10


class TrainingProgress:
    def __init__(self, iteration: int, total_iterations: int, games: int, updates: int,
                 *, stream: TextIO | None = None, label: str | None = None):
        self.iteration = iteration
        self.label = label or f"Iteration {iteration}/{total_iterations}"
        self.total_iterations = total_iterations
        self.games = games
        self.updates = updates
        self.game_units = games * TILES_PER_GAME
        self.resolved_by_game = [0.0] * games
        self.started_games = set()
        self.finished_games = set()
        self.last_game_milestone = -1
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
        line = f"{self.label} | {status} | Overall {overall}%"
        if self.interactive:
            print(f"\r{line:<{self.line_width}}", end="\n" if finish else "", file=self.stream, flush=True)
            self.line_width = 0 if finish else len(line)
        elif milestone:
            print(line, file=self.stream, flush=True)

    def game(self, number: int, resolved: int, total_tiles: int) -> None:
        self.started_games.add(number)
        if resolved == total_tiles:
            self.finished_games.add(number)
        self.resolved_by_game[number - 1] = resolved * TILES_PER_GAME / total_tiles
        units = sum(self.resolved_by_game)
        percent = int(100 * units / self.game_units)
        filled = int(BAR_WIDTH * units / self.game_units)
        bar = "#" * filled + "-" * (BAR_WIDTH - filled)
        milestone = min(4, int(4 * units / self.game_units))
        show_milestone = milestone > self.last_game_milestone
        if show_milestone:
            self.last_game_milestone = milestone
        active = len(self.started_games) - len(self.finished_games)
        self._show(f"Games {len(self.finished_games)}/{self.games} complete, {active} active "
                   f"[{bar}] {percent}%", units, milestone=show_milestone)

    def update(self, completed: int) -> None:
        self._show(f"Weight updates {completed}/{self.updates}", self.game_units + completed,
                   milestone=completed in (0, self.updates))

    def saving(self, status: str = "Saving checkpoint") -> None:
        self._show(status, self.game_units + self.updates)

    def complete(self, status: str) -> None:
        self._show(status, self.iteration_units, finish=True)
