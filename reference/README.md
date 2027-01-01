# ONNX reference workflow

[Project overview](../README.md) · [Quick start](../README.md#try-the-classifier) · [CLI](../README.md#inspect-and-validate-a-file) · [Features](../FEATURES.md)

The checked-in `onnx-ml.proto` comes from the ONNX 1.24.0 Python distribution. The corresponding release supplies the operator history, example generator and reference vectors. The [IR specification](https://onnx.ai/onnx/repo-docs/IR.html) describes the graph rules.

Use Python with ONNX 1.24.0 and NumPy installed. From the project root, run the following commands to regenerate the sources and example.

```sh
npm ci
npm run generate:proto
python scripts/schemas.py
python scripts/example.py
npm test
```

The protobuf generator converts hexadecimal enum literals to decimal before parsing. This preserves their integer values. The schema generator interns type constraints and writes one record per operator revision.

## Upstream vectors

The full upstream corpus is an optional local check. Store the generated data outside the checkout.

```sh
npm run build
cases=$(mktemp -d)
python scripts/export-reference.py "$cases"
node scripts/check-reference.mjs "$cases"
```

The exporter serializes each node model and its dense input and output tensors. The checker validates every model and runs the cases that use implemented inference operators and supported tensor types. Comparisons use the upstream absolute and relative tolerances for floating-point values and exact equality for other elements. The summary accounts for the remaining cases by category.

## Full graphs

Run the nine lightweight ONNX network fixtures locally with the command below. They use synthetic weights and zero-filled inputs. The check compares each tensor with the corresponding upstream output. Allow about 2 GB of memory for the largest graphs.

```sh
light=$(python -c 'import onnx, pathlib; print(pathlib.Path(onnx.__file__).parent / "backend/test/data/light")')
node scripts/check-light.mjs "$light"
```
