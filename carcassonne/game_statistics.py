from collections.abc import Sequence


class GameStatistics:
    """Maintain a score breakdown for a played game."""

    def __init__(self, players: int):
        self.points = [dict.fromkeys(("roads", "cities", "monasteries", "fields"), 0) for _ in range(players)]
        self.meeples_placed = [0] * players
        self.remaining_meeples: tuple[int, ...] | None = None

    def summary(self, scores: Sequence[int], winner: int) -> tuple[dict, ...]:
        if self.remaining_meeples is None:
            raise ValueError("Game statistics are available after final scoring.")
        return tuple({"player": player, "rank": 1 if player == winner else 2, "score": score,
                      "points": self.points[player].copy(), "meeples_placed": self.meeples_placed[player],
                      "remaining_meeples": self.remaining_meeples[player]}
                     for player, score in enumerate(scores))
