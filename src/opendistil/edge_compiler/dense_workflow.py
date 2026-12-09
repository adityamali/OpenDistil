"""Workflow export stage for the Optdigits dense classifier."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin, no_config


_PARAMETERS = ("w_in", "b_in", "w_out", "b_out")


def _export(io: StageIO, _config: dict) -> None:
    import numpy as np

    from opendistil.contracts.dense_classifier import ClassifierWeights
    from opendistil.edge_compiler.dense_classifier_onnx import export_classifier, load_classifier

    archive = np.load(BytesIO(io.read("model")), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected a dense checkpoint in NPZ format")
    with archive:
        if sorted(archive.files) != sorted(_PARAMETERS):
            raise ValueError(f"Dense checkpoint requires exactly {', '.join(_PARAMETERS)}")
        weights = ClassifierWeights(*(archive[name] for name in _PARAMETERS))

    with TemporaryDirectory(prefix="opendistil-onnx-") as scratch:
        model = Path(scratch) / "model.onnx"
        export_classifier(weights, model)
        load_classifier(model)
        io.emit("runtime", model.read_bytes())


def plugins() -> tuple[StagePlugin, ...]:
    return (
        StagePlugin(
            "export.dense_onnx.v1",
            {"model": Port("dense.checkpoint.v1", purpose="model_checkpoint")},
            {"runtime": Output("optdigits.onnx.v1", "model.onnx", "cpu_inference")},
            no_config,
            _export,
        ),
    )
