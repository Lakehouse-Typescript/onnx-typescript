"""Export the official ONNX node models and their dense tensor test vectors."""

from pathlib import Path
import json
import sys

import numpy as np
import onnx
from onnx.backend.test.loader import load_model_tests
from onnx.numpy_helper import from_array

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
manifest = []
for case in load_model_tests(kind="node"):
    model = case.model
    if model is None or not case.data_sets:
        continue
    directory = root / case.name
    directory.mkdir(exist_ok=True)
    (directory / "model.onnx").write_bytes(model.SerializeToString())
    entry = dict(name=case.name, rtol=case.rtol, atol=case.atol, vectors=[])
    for index, (inputs, outputs) in enumerate(case.data_sets):
        tensors = list(inputs) + list(outputs)
        if not all(isinstance(t, (np.ndarray, np.generic, onnx.TensorProto)) for t in tensors):
            continue
        paths = []
        for i, arr in enumerate(tensors):
            tensor = arr if isinstance(arr, onnx.TensorProto) else from_array(np.asarray(arr))
            name = f"{index}-{i}.pb"
            (directory / name).write_bytes(tensor.SerializeToString())
            paths.append(name)
        entry["vectors"].append([paths[:len(inputs)], paths[len(inputs):]])
    manifest.append(entry)
(root / "cases.json").write_text(json.dumps(manifest))
print(f"Exported {len(manifest)} ONNX {onnx.__version__} node models into {root}")
