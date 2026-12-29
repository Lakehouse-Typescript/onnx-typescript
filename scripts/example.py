"""Create the two-score classifier and record reference predictions."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper
from onnx.reference import ReferenceEvaluator

graph = h.make_graph(
    [
        h.make_node("MatMul", ["features", "weights"], ["scores"], name="compare"),
        h.make_node("Add", ["scores", "bias"], ["logits"]),
        h.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        h.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0),
    ],
    "pair_classifier",
    [h.make_tensor_value_info("features", T.FLOAT, ["batch", 2])],
    [h.make_tensor_value_info("probabilities", T.FLOAT, ["batch", 2]),
     h.make_tensor_value_info("label", T.INT64, ["batch"])],
    initializer=[
        numpy_helper.from_array(np.array([[1, -1], [-1, 1]], dtype=np.float32), "weights"),
        h.make_tensor("bias", T.FLOAT, [2], [0, 0]),
    ],
)
model = h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 18)], producer_name="onnx.helper")
h.set_model_props(model, {"classes": "first,second"})
onnx.checker.check_model(model, full_check=True)
onnx.save(model, Path(__file__).resolve().parents[1] / "examples/classifier.onnx")
print(ReferenceEvaluator(model).run(None, {"features": np.array([[2, 1], [0, 2]], dtype=np.float32)}))
