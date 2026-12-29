"""Train and use a fully convolutional policy/value model on engine decisions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from os import PathLike

import keras
import numpy as np
from keras import layers, ops

from carcassonne.carcassonne_game import winner_from_scores
from carcassonne.objects.actions.action import Action

from .encoding import ACTION_FEATURES, ACTION_KINDS, BOARD_FEATURES, FIELD_TOKEN_FEATURES, GAME_FEATURES, EncodedPosition


class Outcome(IntEnum):
    LOSS = 0
    WIN = 1

    @classmethod
    def from_scores(cls, scores: Sequence[int], player: int, *, first_player: int = 0) -> "Outcome":
        return cls.WIN if player == winner_from_scores(scores, first_player=first_player) else cls.LOSS


@dataclass(frozen=True)
class TrainingExample:
    position: EncodedPosition
    policy: Mapping[Action, float]
    outcome: Outcome


@dataclass(frozen=True)
class Prediction:
    policy: dict[Action, float]
    outcomes: dict[Outcome, float]

    @property
    def expected_value(self) -> float:
        return self.outcomes[Outcome.WIN] - self.outcomes[Outcome.LOSS]


def build_model(*, channels: int = 64, blocks: int = 4, learning_rate: float = 1e-3) -> keras.Model:
    board = keras.Input((None, None, BOARD_FEATURES), name="board")
    board_mask = keras.Input((None, None, 1), name="board_mask")
    game = keras.Input((GAME_FEATURES,), name="game")
    action_indices = keras.Input((None,), dtype="int32", name="action_indices")
    actions = keras.Input((None, ACTION_FEATURES), name="actions")
    action_fields = keras.Input((None, None, FIELD_TOKEN_FEATURES), name="action_fields")

    # Mask after every spatial layer so batch padding cannot affect the real board.
    spatial = layers.Conv2D(channels, 3, padding="same", activation="relu")(board) * board_mask
    for _ in range(blocks):
        residual = layers.Conv2D(channels, 3, padding="same", activation="relu")(spatial) * board_mask
        residual = layers.Conv2D(channels, 3, padding="same")(residual)
        spatial = layers.ReLU()(spatial + residual) * board_mask

    occupied_or_frontier = ops.sum(board[..., :2], axis=-1, keepdims=True)
    totals = ops.sum(spatial * occupied_or_frontier, axis=(1, 2))
    pooled = totals / ops.maximum(ops.sum(occupied_or_frontier, axis=(1, 2)), 1.0)
    context = layers.Concatenate()([pooled, game])
    context = layers.Dense(channels, activation="relu")(context)

    # A pass has no associated square. The same shared head scores every legal action.
    flat_board = layers.Reshape((-1, channels))(spatial)
    square_features = ops.take_along_axis(flat_board, action_indices[..., None], axis=1)
    square_features = square_features * ops.sum(actions[..., :2], axis=-1, keepdims=True)
    field_mask = action_fields[..., :1]
    fields = layers.Dense(max(1, channels // 2), activation="relu")(action_fields) * field_mask
    field_count = ops.sum(field_mask, axis=-2)
    field_context = ops.sum(fields, axis=-2) / ops.maximum(field_count, 1.0)
    action_features = layers.Concatenate()([square_features, actions, field_context])
    local = layers.Dense(channels)(action_features)
    global_context = layers.Dense(channels)(context)
    hidden = layers.ReLU()(local + global_context[:, None, :])
    logits = ops.squeeze(layers.Dense(1)(hidden), axis=-1)
    valid_actions = ops.any(actions[..., :ACTION_KINDS] > 0, axis=-1)
    policy = layers.Softmax(name="policy")(ops.where(valid_actions, logits, -1e9))
    value = layers.Dense(len(Outcome), activation="softmax", name="value")(context)

    model = keras.Model(
        inputs={"board": board, "board_mask": board_mask, "game": game,
                "action_indices": action_indices, "actions": actions, "action_fields": action_fields},
        outputs={"policy": policy, "value": value},
        name="carcassonne_policy_value",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss={"policy": keras.losses.CategoricalCrossentropy(), "value": keras.losses.CategoricalCrossentropy()},
        jit_compile=False,
    )
    model.optimizer.build(model.trainable_variables)
    return model


def _batch_inputs(positions: Sequence[EncodedPosition]) -> dict[str, np.ndarray]:
    if not positions:
        raise ValueError("A batch requires at least one decision.")
    count = len(positions)
    height = max(position.board.shape[0] for position in positions)
    width = max(position.board.shape[1] for position in positions)
    # A forced action still uses the same masked categorical head.
    max_actions = max(2, max(len(position.actions) for position in positions))
    boards = np.zeros((count, height, width, BOARD_FEATURES), dtype=np.float32)
    masks = np.zeros((count, height, width, 1), dtype=np.float32)
    indices = np.zeros((count, max_actions), dtype=np.int32)
    features = np.zeros((count, max_actions, ACTION_FEATURES), dtype=np.float32)
    max_fields = max(1, max(len(fields) for position in positions for fields in position.action_fields))
    field_features = np.zeros((count, max_actions, max_fields, FIELD_TOKEN_FEATURES), dtype=np.float32)
    for index, position in enumerate(positions):
        rows, columns, _ = position.board.shape
        size = len(position.actions)
        boards[index, :rows, :columns] = position.board
        masks[index, :rows, :columns] = 1
        indices[index, :size] = position.action_squares[:, 0] * width + position.action_squares[:, 1]
        features[index, :size] = position.action_features
        for action_index, fields in enumerate(position.action_fields):
            field_features[index, action_index, :len(fields)] = fields
    return {"board": boards, "board_mask": masks, "game": np.stack([p.game for p in positions]),
            "action_indices": indices, "actions": features, "action_fields": field_features}


class PolicyValueModel:
    """Model interface for batched inference, one optimization step and checkpoints."""

    def __init__(self, network: keras.Model | None = None):
        self.network = network if network is not None else build_model()

    def predict(self, position: EncodedPosition) -> Prediction:
        return self.predict_batch([position])[0]

    def predict_batch(self, positions: Sequence[EncodedPosition]) -> list[Prediction]:
        outputs = self.network(_batch_inputs(positions), training=False)
        policies = ops.convert_to_numpy(outputs["policy"])
        values = ops.convert_to_numpy(outputs["value"])
        return [
            Prediction(
                policy={action: float(prob) for action, prob in zip(position.actions, policy)},
                outcomes={outcome: float(value[outcome]) for outcome in Outcome},
            )
            for position, policy, value in zip(positions, policies, values)
        ]

    def train_batch(self, examples: Sequence[TrainingExample]) -> dict[str, float]:
        inputs = _batch_inputs([example.position for example in examples])
        policies = np.zeros(inputs["actions"].shape[:2], dtype=np.float32)
        values = np.zeros((len(examples), len(Outcome)), dtype=np.float32)
        for index, example in enumerate(examples):
            actions = example.position.actions
            if not set(example.policy).issubset(actions):
                raise ValueError("Policy targets must use only legal actions.")
            weights = np.array([example.policy.get(action, 0) for action in actions], dtype=np.float64)
            total = weights.sum()
            if not np.isfinite(total) or total <= 0 or np.any(weights < 0):
                raise ValueError("Policy targets must have finite, nonnegative weights and positive total weight.")
            policies[index, :len(actions)] = weights / total
            values[index, Outcome(example.outcome)] = 1
        self.network.reset_metrics()
        metrics = self.network.train_on_batch(inputs, {"policy": policies, "value": values}, return_dict=True)
        return {name: float(value) for name, value in metrics.items()}

    def save(self, path: str | PathLike) -> None:
        self.network.save(path)

    @classmethod
    def load(cls, path: str | PathLike) -> "PolicyValueModel":
        network = keras.models.load_model(path)
        shapes = {tensor.name: tensor.shape[-1] for tensor in network.inputs}
        if any(shapes.get(name) != width for name, width in (
                ("board", BOARD_FEATURES), ("game", GAME_FEATURES), ("actions", ACTION_FEATURES),
                ("action_fields", FIELD_TOKEN_FEATURES))) or network.get_layer("value").units != len(Outcome):
            raise ValueError("Checkpoint uses an incompatible feature or outcome layout. Start with a new PolicyValueModel.")
        return cls(network)
