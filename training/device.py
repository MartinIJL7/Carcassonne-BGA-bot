"""Select the TensorFlow device before loading or building a model."""

from argparse import ArgumentParser

import tensorflow as tf


def add_device_argument(parser: ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="TensorFlow device. GPU mode requires a working GPU runtime.")


def configure_device(device: str, *, threads: int | None = None) -> str:
    if threads is not None:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        return "CPU"
    if device != "gpu":
        raise ValueError(f"Unknown TensorFlow device {device!r}.")

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("TensorFlow cannot see a GPU. On Windows, follow the WSL2 GPU setup in README.md.")

    gpu = gpus[0]
    tf.config.set_visible_devices(gpu, "GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    # Use float32 precision for operations that would otherwise allow TF32 on newer cards.
    tf.config.experimental.enable_tensor_float_32_execution(False)
    try:
        with tf.device("/GPU:0"):
            probe = tf.linalg.matmul(tf.ones((2, 2)), tf.ones((2, 2)))
            probe.numpy()
    except tf.errors.OpError as error:
        raise RuntimeError(f"TensorFlow could not run a calculation on the GPU: {error}") from error
    if tf.DeviceSpec.from_string(probe.device).device_type != "GPU":
        raise RuntimeError("TensorFlow placed the GPU test calculation on the CPU.")
    name = tf.config.experimental.get_device_details(gpu).get("device_name", "")
    return f"GPU ({name})" if name else "GPU"
