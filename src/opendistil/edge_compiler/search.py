"""Export the binary search relevance scorer and load it for offline CPU ranking."""

from io import BytesIO

from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin, no_config


def load_session(data: bytes):
    """Bind the deployed model to one CPU thread, with no fallback providers."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(data, sess_options=options, providers=providers)
    session.disable_fallback()
    if session.get_providers() != providers:
        raise RuntimeError("Search requires CPU-only execution")
    return session


def _export(io: StageIO, _config: dict) -> None:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    archive = np.load(BytesIO(io.read("model")), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected an NPZ search checkpoint")
    with archive:
        names = ("w_in", "b_in", "w_out", "b_out")
        if sorted(archive.files) != sorted(names):
            raise ValueError("Unexpected search checkpoint parameters")
        width = archive["b_in"].size
        if not width:
            raise ValueError("Empty hidden layer")
        shapes = ((10, width), (width,), (width, 2), (2,))
        tensors = []
        for name, shape in zip(names, shapes, strict=True):
            array = archive[name]
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Invalid search checkpoint parameter {name}")
            tensors.append(numpy_helper.from_array(array, name=name))

    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["features", "w_in", "b_in"], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["activated"]),
            helper.make_node("Gemm", ["activated", "w_out", "b_out"], ["logits"]),
        ],
        "opendistil_search",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 10])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2])],
        initializer=tensors,
    )
    model = helper.make_model(graph, producer_name="OpenDistil", ir_version=10,
                              opset_imports=[helper.make_opsetid("", 17)])
    helper.set_model_props(model, {"catalog_sha256": io.digest("catalog"), "features_version": "1"})
    onnx.checker.check_model(model, full_check=True)
    payload = model.SerializeToString(deterministic=True)
    load_session(payload)
    io.emit("runtime", payload)


def plugins() -> tuple[StagePlugin, ...]:
    return (StagePlugin(
        "export.search_onnx.v1",
        {
            "model": Port("search.checkpoint.v1", purpose="model_checkpoint"),
            "catalog": Port("search.catalog.v1", purpose="inference"),
        },
        {"runtime": Output("search.onnx.v1", "model.onnx", "cpu_inference")},
        no_config, _export,
    ),)
