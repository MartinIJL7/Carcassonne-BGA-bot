"""Observation-based Monte Carlo tree search for the two-player base game."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite, sqrt, tanh
from random import Random
from typing import TYPE_CHECKING

from carcassonne.board_analysis import analyze_position
from carcassonne.carcassonne_game import winner_from_scores
from carcassonne.carcassonne_game_state import CarcassonneGameState
from carcassonne.objects.actions.action import Action
from carcassonne.objects.game_phase import GamePhase
from carcassonne.tile_inventory import TileInventory
from carcassonne.tile_sets.base_deck import base_tiles
from carcassonne.tile_sets.supplementary_rules import SupplementaryRule
from carcassonne.utils.action_util import ActionUtil
from carcassonne.utils.state_updater import StateUpdater

from .encoding import EncodedPosition, encode_position

if TYPE_CHECKING:
    from .model import PolicyValueModel, Prediction


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 2
    max_depth: int = 12
    exploration: float = 1.5

    def __post_init__(self):
        if self.simulations < 1 or self.max_depth < 1 or not isfinite(self.exploration) or self.exploration <= 0:
            raise ValueError("Search needs positive simulation, depth, and exploration settings.")


@dataclass(frozen=True)
class SearchResult:
    visits: dict[Action, int]
    policy: dict[Action, float]
    encoded_position: EncodedPosition | None = field(default=None, compare=False, repr=False)


@dataclass
class _Edge:
    prior: float
    visits: int = 0
    total_value: float = 0.0

    def selection_score(self, exploration: float) -> float:
        mean = self.total_value / max(1, self.visits)
        return mean + exploration * self.prior / (1 + self.visits)


class _Node:
    def __init__(self, priors: dict[Action, float]):
        self.edges = {action: _Edge(prior) for action, prior in priors.items()}

    def select(self, exploration: float, rng: Random) -> tuple[Action, _Edge]:
        scale = exploration * sqrt(1 + sum(edge.visits for edge in self.edges.values()))
        # A seeded random order breaks equal scores without favoring a board coordinate.
        options = list(self.edges.items())
        rng.shuffle(options)
        return max(options, key=lambda option: option[1].selection_score(scale))


class WorldSampler:
    """Rebuild a simulation state from public evidence and a sampled unseen inventory."""

    def __init__(self, observation: dict):
        self.player = observation["player"]
        if (observation["players"] != 2 or observation["supplementary_rules"] != [SupplementaryRule.FARMERS.value]
                or self.player not in (0, 1) or self.player != observation["current_player"]):
            raise ValueError("Search requires the acting player's two-player base game observation with farmers.")
        held_tile = observation["held_tile"]
        self.hand_sizes = tuple(observation["hand_sizes"])
        if (len(self.hand_sizes) != 2 or any(size not in (0, 1) for size in self.hand_sizes)
                or self.hand_sizes[self.player] != int(held_tile is not None)):
            raise ValueError("A search observation must include the acting player's visible hand.")
        # Never accept the true deck, full hands, or a revealed opponent tile at an acting decision.
        visible_hands = [None, None]
        visible_hands[self.player] = held_tile
        snapshot = {**observation, "deck": [], "held_tiles": visible_hands, "opponent_tile": None}
        self.inventory = TileInventory(snapshot, (tile["description"] for row in observation["board"]
                                                   for tile in row if tile is not None))
        self.template = CarcassonneGameState.from_json(snapshot)

    def sample(self, rng: Random) -> CarcassonneGameState:
        state = self.template.simple_copy()
        unseen = self.inventory.sample_unseen(rng)
        opponent = 1 - self.player
        if self.hand_sizes[opponent]:
            state.held_tiles[opponent] = base_tiles[unseen.pop()]
        state.deck = [base_tiles[name] for name in unseen]
        return state


def _view_key(observation: dict) -> str:
    occupied = [(row, column, tile["description"], tile["turns"])
                for row, board_row in enumerate(observation["board"])
                for column, tile in enumerate(board_row) if tile is not None]
    return json.dumps((occupied, observation["current_player"], observation["phase"], observation["held_tile"],
                       observation["hand_sizes"], observation["pile_size"], observation["discarded_tiles"],
                       observation["scores"], observation["meeples"], observation["placed_meeples"],
                       observation["last_tile_action"], observation["first_player"]), sort_keys=True)


def _terminal_value(state: CarcassonneGameState, root_player: int) -> float:
    return 1.0 if winner_from_scores(state.scores, first_player=state.first_player) == root_player else -1.0


class MonteCarloSearch:
    """Search the root player's decisions and sample observation-only opponent replies."""

    def __init__(self, config: SearchConfig = SearchConfig(), model: "PolicyValueModel | None" = None):
        self.config = config
        self.model = model

    def search(self, observation: dict, legal_actions: Sequence[Action], rng: Random, *,
               explore: bool = False) -> SearchResult:
        actions = tuple(legal_actions)
        if not actions or len(set(actions)) != len(actions):
            raise ValueError("Search requires a nonempty list of distinct legal actions.")
        sampler = WorldSampler(observation)
        if sampler.template.phase == GamePhase.TILES and sampler.template.next_tile is None:
            raise ValueError("Search requires a live decision.")
        if set(actions) != set(ActionUtil.get_possible_actions(sampler.template)):
            raise ValueError("Search actions must match the engine's legal actions for the observation.")
        if len(actions) == 1:
            return SearchResult({actions[0]: 0}, {actions[0]: 1.0})

        nodes: dict[str, _Node] = {}
        predictions: dict[str, Prediction] = {}
        position = None
        prediction = None
        if self.model is not None:
            position = encode_position(observation, actions)
            prediction = self.model.predict(position)
        priors = self._priors(actions, prediction)
        if explore:
            noise = [rng.gammavariate(0.3, 1.0) for _ in priors]
            total_noise = sum(noise)
            priors = {action: 0.75 * prior + 0.25 * sample / total_noise
                      for (action, prior), sample in zip(priors.items(), noise)}
        root = _Node(priors)
        for _ in range(self.config.simulations):
            self._simulate(sampler.sample(rng), sampler.player, root, nodes, predictions, rng)

        visits = {action: edge.visits for action, edge in root.edges.items()}
        count = sum(visits.values())
        return SearchResult(visits, {action: visits[action] / count for action in visits}, encoded_position=position)

    @staticmethod
    def _priors(actions: Sequence[Action], prediction: "Prediction | None") -> dict[Action, float]:
        if prediction is None:
            return dict.fromkeys(actions, 1 / len(actions))
        return {action: prediction.policy[action] for action in actions}

    def _prediction(self, view: dict, key: str, actions: Sequence[Action],
                    predictions: "dict[str, Prediction]") -> "Prediction":
        if key not in predictions:
            predictions[key] = self.model.predict(encode_position(view, actions))
        return predictions[key]

    def _simulate(self, state: CarcassonneGameState, root_player: int, root: _Node,
                  nodes: dict[str, _Node], predictions: "dict[str, Prediction]", rng: Random) -> None:
        path: list[_Edge] = []
        rollout = False
        for depth in range(self.config.max_depth):
            if state.is_terminated():
                break
            if depth == 0:
                action, edge = root.select(self.config.exploration, rng)
                path.append(edge)
            else:
                actions = ActionUtil.get_possible_actions(state)
                if len(actions) == 1:
                    action = actions[0]
                elif rollout or (state.current_player != root_player and self.model is None):
                    action = rng.choice(actions)
                else:
                    view = state.observation(state.current_player)
                    key = _view_key(view)
                    prediction = self._prediction(view, key, actions, predictions) if self.model is not None else None
                    if state.current_player != root_player:
                        action = rng.choices(actions, weights=[prediction.policy[choice] for choice in actions])[0]
                    elif key in nodes:
                        action, edge = nodes[key].select(self.config.exploration, rng)
                        path.append(edge)
                    else:
                        nodes[key] = _Node(self._priors(actions, prediction))
                        if prediction is not None:
                            self._backup(path, prediction.expected_value)
                            return
                        rollout = True
                        action = rng.choice(actions)
            state = StateUpdater.apply_action(state, action)

        if state.is_terminated():
            value = _terminal_value(state, root_player)
        elif self.model is not None:
            view = state.observation(state.current_player)
            prediction = self._prediction(view, _view_key(view), ActionUtil.get_possible_actions(state), predictions)
            value = prediction.expected_value if state.current_player == root_player else -prediction.expected_value
        else:
            scores = analyze_position(state.observation(root_player)).projected_scores
            tie_advantage = 0.5 if root_player != state.first_player else -0.5
            value = tanh((scores[root_player] - scores[1 - root_player] + tie_advantage) / 20)
        self._backup(path, value)

    @staticmethod
    def _backup(path: list[_Edge], value: float) -> None:
        for edge in path:
            edge.visits += 1
            edge.total_value += value


