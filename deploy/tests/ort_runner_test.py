import pathlib
import shutil
import subprocess
import sys

import onnx
from onnx import TensorProto, helper


def tensor(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def save(path, nodes, inputs, outputs, constants, metadata=None):
    graph = helper.make_graph(nodes, path.stem, inputs, outputs, constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    for key, value in (metadata or {}).items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.checker.check_model(model)
    onnx.save(model, path)


directory = pathlib.Path(sys.argv[2])
directory.mkdir(parents=True, exist_ok=True)
if (directory / "trt_cache").exists():
    shutil.rmtree(directory / "trt_cache")
save(directory / "recurrent.onnx", [
    helper.make_node("Add", ["obs", "h_in"], ["sum"]),
    helper.make_node("Add", ["sum", "one"], ["actions"]),
    helper.make_node("Identity", ["actions"], ["h_out"]),
], [tensor("obs", [1, 12]), tensor("h_in", [1, 12])],
    [tensor("actions", [1, 12]), tensor("h_out", [1, 12])],
    [helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])])

save(directory / "skill.onnx", [
    helper.make_node("Slice", ["history", "start", "end", "axis"], ["history_slice"]),
    helper.make_node("ReduceMean", ["height_map"], ["height_mean"], axes=[1, 2, 3], keepdims=0),
    helper.make_node("Add", ["history_slice", "height_mean"], ["sum"]),
    helper.make_node("Gather", ["history", "gravity_z_indices"], ["gravity_z"], axis=1),
    helper.make_node("ReduceProd", ["gravity_z"], ["gravity_product"], axes=[1], keepdims=1),
    helper.make_node("Div", ["sum", "gravity_product"], ["actions"]),
    helper.make_node("Slice", ["actions", "w_start", "w_end", "axis"], ["w_slice"]),
    helper.make_node("Softmax", ["w_slice"], ["expert_weights"], axis=1),
], [tensor("history", ["batch", 450]), tensor("height_map", ["batch", 2, 17, 11])],
    [tensor("actions", ["batch", 12]), tensor("expert_weights", ["batch", 4])],
    [helper.make_tensor(name, TensorProto.INT64, [1], [value])
     for name, value in [("start", 0), ("end", 12), ("axis", 1), ("w_start", 0), ("w_end", 4)]] +
    [helper.make_tensor("gravity_z_indices", TensorProto.INT64, [10], list(range(32, 60, 3)))],
    metadata={"expert_order": '["mixed","stairs","climb","fast"]'})

save(directory / "nonfinite.onnx", [helper.make_node("Div", ["obs", "zero"], ["actions"])],
     [tensor("obs", [1, 12])], [tensor("actions", [1, 12])],
     [helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])])

for backend in ["cpu", "cuda", "tensorrt", "default"]:
    # CPU-only ORT must fall back cleanly; GPU ORT exercises provider registration and caching.
    if backend == "default" and (directory / "trt_cache").exists():
        shutil.rmtree(directory / "trt_cache")
    subprocess.run([sys.argv[1], str(directory), backend], check=True)
