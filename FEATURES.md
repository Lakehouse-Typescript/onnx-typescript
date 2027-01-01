# Compatibility

[Project overview](README.md) · [Quick start](README.md#try-the-classifier) · [CLI](README.md#inspect-and-validate-a-file)

[Graphs](#graphs) · [TypeScript CPU inference](#typescript-cpu-inference) · [Table inputs](#table-inputs) · [Optional runtime](#optional-runtime) · [Local reference results](#local-reference-results)

## Graphs

The library uses the [ONNX 1.24.0 protobuf definitions](https://github.com/onnx/onnx/blob/v1.24.0/onnx/onnx-ml.proto) and 675 historical operator schema revisions. Validation covers IR versions 1 through 14, the standard domain through opset 29, and `ai.onnx.ml` through opset 5.

- `inspectModel` summarizes the producer, versions, imports, metadata, local functions and main graph. `inspectGraph` also accepts a graph from a node attribute. A scalar has shape `[]`, an unknown dimension is `null`, and a symbolic dimension keeps its name. A `null` shape denotes an unspecified rank.
- `validateModel` returns `{ valid, errors, warnings }`. `checkModel` throws `ModelValidationError` with the same errors. Checks include graph ordering, unique definitions, scope, initializers, tensor storage, function calls, operator versions, argument counts, attributes and known element types. Imported custom operators with an unknown schema produce a warning.
- Static shape checks cover common broadcast, matrix and layout operations where dimensions are available. CPU execution checks concrete input and output types, ranks, fixed dimensions and shared dimension names for each run.
- A model can pass structural validation and use operators that require a separate execution provider. The CPU executor reports the failing node and operator in an `ExecutionError`.

## TypeScript CPU inference

The CPU session targets tensor inference with standard opsets 7 through 29. `supportedOperators` lists the implemented operator names. The list describes kernel availability. Each kernel has its own supported types, versions and attributes.

For batched dense projections, `MatMul` and `Gemm` use a specialized loop when the inputs are float32 or float64 and share a row-major weight matrix of shape `[K, N]`. It computes up to four output columns together in the original summation order. `Gemm` also supports a shared row bias in this loop. Transposed inputs and other bias layouts use the general kernel.

| Family | Examples |
| --- | --- |
| Arithmetic and comparison | Add, Mul, Div, Pow, Where, Equal, Greater, IsNaN |
| Linear algebra and activations | MatMul, Gemm, Relu, Gelu, Sigmoid, Softmax, LogSoftmax |
| Convolution and pooling | Conv with groups and dilations, MaxPool, AveragePool, LpPool, global pooling |
| Normalization | LRN, BatchNormalization and Dropout in inference mode, InstanceNormalization, LayerNormalization |
| Indexing and layout | Reshape, Transpose, Slice, Gather, GatherND, Split, Concat, Pad, Expand, TopK |
| Generation and reduction | Constant, ConstantOfShape, Range, ArgMax, ReduceSum, ReduceMean, ReduceLogSumExp |
| Graph execution | Local functions, outer-scope captures, If, Loop, Scan |

Tensors use flat row-major storage and have `type`, `dims`, `data` and `size`. Supported types are `float16`, `bfloat16`, `float32`, `float64`, signed and unsigned 8/16/32/64-bit integers, `bool` and `string`. Half-precision values are rounded to their declared format and exposed in a Float32Array. Boolean storage uses Uint8Array. The two 64-bit integer types use bigint typed arrays.

The session reads inline raw and typed weights, expands sparse initializers and resolves external files supplied by the caller. Feed values can override initializers declared as graph inputs. Intermediate buffers become eligible for collection after their last consumer. Fetching named values keeps them available for inspection.

The CPU allocation guard is 134,217,728 elements per generated output. The default loop and scan limit is 10,000 iterations, configurable with `maxLoopIterations`. Nested graph and function calls have a depth limit of 64. Use process or worker isolation and resource limits appropriate for the source of a model.

## Table inputs

`createTableFeeds(model, options)` prepares dense vectors `[rows]` and matrices `[rows, width]` for either session backend. Match a column by the graph input name or supply an ordered list per input, such as `{ columns: { features: ["distance", "stops"] } }`. Inputs with default initializers keep their stored values.

Pass records with own properties or an `arrow-typescript` table or record batch. The adapter reads only the selected vectors in row order. Match numbers, booleans and strings to the declared tensor types. Use `bigint` for full-width 64-bit IDs. Integer values supplied to floating-point tensors must be safe integers that the target precision can represent exactly. Convert dates, timestamps and decimals to the model's chosen units first.

By default, supply a finite value for every numeric cell. Set `{ nulls: "nan" }` to pass `null` and `NaN` as floating-point NaNs to a graph with an imputer. Each input column remains required.

## Optional runtime

`createRuntimeSession` accepts ONNX Runtime's JavaScript module and session options. It provides asynchronous inference on dense tensors, downloads device results when needed and waits for outstanding runs during release. The provider determines its supported operators and model versions. Use the TypeScript CPU backend for `bfloat16` feeds.

## Local reference results

The ONNX 1.24.0 node corpus contains 2,228 models. All 2,228 passed validation. The CPU checks compared 1,295 cases with upstream output types, shapes, values and tolerances. The other cases used additional operators (751), additional tensor types (148), non-tensor values (26) or training behavior (8). The [reference workflow](reference/README.md) reproduces this breakdown.
