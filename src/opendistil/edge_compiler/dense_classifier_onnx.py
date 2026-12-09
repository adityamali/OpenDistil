"""Self-contained ONNX export and CPU inference for the Optdigits classifier."""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper

from opendistil.contracts.dense_classifier import ClassifierWeights


_PIXELS = 64
_CLASS_ORDER = list(range(10))
_CPU_PROVIDER = "CPUExecutionProvider"


def export_classifier(weights: ClassifierWeights, path: Path) -> None:
    """Write a float32 model that accepts flattened uint8 pixel counts."""
    w_in, b_in, w_out, b_out = weights.w_in, weights.b_in, weights.w_out, weights.b_out
    tensors = {"w_in": w_in, "b_in": b_in, "w_out": w_out, "b_out": b_out}
    for name, tensor in tensors.items():
        if tensor.dtype != np.float32 or not np.isfinite(tensor).all():
            raise ValueError(f"{name} must contain finite float32 parameters")

    if b_in.ndim != 1 or not b_in.size:
        raise ValueError("b_in must define a nonempty hidden layer")
    hidden_width = b_in.size
    classes = len(_CLASS_ORDER)
    if w_in.shape != (_PIXELS, hidden_width) or w_out.shape != (hidden_width, classes):
        raise ValueError("weight matrices do not match the pixel, hidden, and class dimensions")
    if b_out.shape != (classes,):
        raise ValueError("b_out must contain one bias per class")

    tensors["pixel_scale"] = np.asarray(16, dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["pixels"], ["float_pixels"], to=TensorProto.FLOAT),
            helper.make_node("Div", ["float_pixels", "pixel_scale"], ["scaled_pixels"]),
            helper.make_node("Gemm", ["scaled_pixels", "w_in", "b_in"], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["activated"]),
            helper.make_node("Gemm", ["activated", "w_out", "b_out"], ["logits"]),
        ],
        "opendistil_optdigits",
        [helper.make_tensor_value_info("pixels", TensorProto.UINT8, ["batch", _PIXELS])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", classes])],
        initializer=[numpy_helper.from_array(tensor, name=name) for name, tensor in tensors.items()],
    )
    model = helper.make_model(
        graph,
        producer_name="OpenDistil",
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    helper.set_model_props(
        model,
        {
            "class_order": json.dumps(_CLASS_ORDER),
            "source_doi": "10.24432/C50P49",
            "source_dataset_attribution": (
                "Alpaydin, E. and Kaynak, C. (1998), Optical Recognition of Handwritten "
                "Digits, UCI Machine Learning Repository."
            ),
            "source_dataset_license": "CC-BY-4.0",
            "source_dataset_license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_dataset_url": (
                "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits"
            ),
            "input_preprocessing": "Flatten 8 by 8 pixel counts in row order and divide by 16.",
        },
    )
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString(deterministic=True))


class ONNXClassifier:
    """An ONNX Runtime session bound explicitly to the CPU provider."""

    def __init__(self, session: ort.InferenceSession) -> None:
        self._session = session

    @property
    def providers(self) -> tuple[str, ...]:
        return tuple(self._session.get_providers())

    def predict_logits(self, pixels: NDArray[np.uint8]) -> NDArray[np.float32]:
        if pixels.dtype != np.uint8 or pixels.ndim != 2 or pixels.shape[1] != _PIXELS:
            raise ValueError("pixels must be a uint8 array with shape (batch, 64)")
        if (pixels > 16).any():
            raise ValueError("pixel counts must be in the range 0 through 16")
        return self._session.run(["logits"], {"pixels": pixels})[0]


def load_classifier(path: Path) -> ONNXClassifier:
    """Load one self-contained artifact with sequential CPU execution."""
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(path.read_bytes(), sess_options=options, providers=[_CPU_PROVIDER])
    session.disable_fallback()
    if session.get_providers() != [_CPU_PROVIDER]:
        raise RuntimeError(f"Expected CPU-only ONNX execution, got {session.get_providers()}")
    return ONNXClassifier(session)
