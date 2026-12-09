"""Shared parameters for the dense ReLU image-classification plugin."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import float32
    from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class ClassifierWeights:
    w_in: "NDArray[float32]"
    b_in: "NDArray[float32]"
    w_out: "NDArray[float32]"
    b_out: "NDArray[float32]"
