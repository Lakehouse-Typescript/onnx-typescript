import test from "node:test";
import assert from "node:assert/strict";
import { ModelProto } from "../dist/generated/onnx-ml_pb.js";
import { checkModel, validateModel, ModelValidationError } from "../dist/validate.js";

function tensor(name, dims = [2], elemType = 1) {
  const dim = dims.map(d => d === null ? {} : typeof d === "string" ? { dimParam: d } : { dimValue: d });
  return { name, type: { tensorType: { elemType, shape: { dim } } } };
}

const node = (opType, input, output = ["y"], extra = {}) => ({ opType, input, output, ...extra });
const attr = (name, i) => ({ name, type: "INT", i });
function model(graph = {}, rest = {}) {
  return ModelProto.fromJson({
    irVersion: 10, opsetImport: [{ version: 18 }],
    graph: { name: "main", input: [tensor("x")], output: [tensor("y")], node: [node("Identity", ["x"])], ...graph },
    ...rest,
  });
}
function reject(value, ...codes) {
  const { valid, errors } = validateModel(value);
  assert.equal(valid, false);
  for (const code of codes) assert.ok(errors.some(d => d.code === code), `${code} missing from ${JSON.stringify(errors)}`);
  assert.throws(() => checkModel(value), e => {
    assert.ok(e instanceof ModelValidationError);
    assert.deepEqual(e.errors, errors);
    assert.ok(e.message.includes(errors[0].path));
    return true;
  });
}

test("aggregates diagnostics with paths and preserves the model", () => {
  const m = model({
    name: "", node: [node("Identity", ["future"], ["x"]), node("Identity", ["x"], ["future"])],
    output: [tensor("missing")], input: [tensor("x"), tensor("x")],
  });
  const bytes = ModelProto.encode(m);
  reject(m, "MISSING_NAME", "DUPLICATE_VALUE", "UNDEFINED_INPUT", "UNDEFINED_OUTPUT");
  assert.equal(validateModel(m).errors.find(e => e.code === "UNDEFINED_INPUT").path, "graph.node[0].input[0]");
  assert.deepEqual(ModelProto.encode(m), bytes);
});

test("IR and operator version boundaries", () => {
  reject(ModelProto.create(), "IR_VERSION", "MISSING_GRAPH", "MISSING_OPSET");
  reject(model({}, { irVersion: 15 }), "IR_VERSION");
  reject(model({}, { opsetImport: [{ version: 30 }] }), "OPSET_VERSION");
  reject(model({}, { opsetImport: [{ version: 18 }, { domain: "ai.onnx", version: 18 }] }), "DUPLICATE_OPSET");
  reject(model({}, { metadataProps: [{ key: "x" }, { key: "x" }] }), "DUPLICATE_KEY");
  reject(model({ initializer: [{ name: "bias", dataType: 1, floatData: [1] }] }, { irVersion: 3 }), "INITIALIZER_INPUT");
  checkModel(model({}, { irVersion: 2, opsetImport: [] }));
  checkModel(model({}, { opsetImport: [{ domain: "ai.onnx", version: 18 }] }));
});

test("schema resolution uses the imported opset and optional slots", () => {
  const old = { node: [node("Clip", ["x"], ["y"], { attribute: [{ name: "min", type: "FLOAT", f: 1 }] })] };
  checkModel(model(old, { opsetImport: [{ version: 10 }] }));
  reject(model(old), "UNKNOWN_ATTRIBUTE");
  checkModel(model({ input: [tensor("x"), tensor("max", [])], node: [node("Clip", ["x", "", "max"])] }));
  reject(model({ node: [node("Add", ["x", ""])] }), "REQUIRED_VALUE");
  reject(model({ node: [node("Add", ["x"])] }), "ARITY");
  reject(model({ node: [node("Missing", ["x"])] }), "UNKNOWN_OPERATOR");
  reject(model({ node: [node("Upsample", ["x", "x"])] }), "DEPRECATED_OPERATOR");
  reject(model({ node: [node("Concat", ["x"])] }), "MISSING_ATTRIBUTE");
  reject(model({ node: [node("Softmax", ["x"], ["y"], {
    attribute: [attr("axis", 0), { name: "axis", type: "FLOAT", i: 5 }],
  })] }), "DUPLICATE_ATTRIBUTE", "ATTRIBUTE_TYPE");
  reject(model({ node: [node("Constant", [])] }), "CONSTANT_VALUE");
});

test("custom domains must be imported and produce a separate warning", () => {
  const graph = { node: [node("Add", ["x"], ["y"], { domain: "org.example" })] };
  reject(model(graph), "MISSING_OPSET");
  const m = model(graph, { opsetImport: [{ domain: "org.example", version: 1 }] });
  const result = validateModel(m);
  assert.equal(result.valid, true);
  assert.deepEqual(result.errors, []);
  assert.equal(result.warnings[0].code, "CUSTOM_OPERATOR");
  checkModel(m);
});

test("tensor declarations distinguish scalars, symbolic sizes, rank and element types", () => {
  checkModel(model({ input: [tensor("x", ["batch", null])], output: [tensor("y", [5, 7])] }));
  checkModel(model({ input: [tensor("x", [])], output: [tensor("y", [])] }));
  reject(model({ input: [{ name: "x" }] }), "MISSING_TYPE");
  reject(model({ input: [{ name: "x", type: { tensorType: { elemType: 1 } } }] }), "MISSING_SHAPE");
  reject(model({ input: [tensor("x", [-1])] }), "DIMENSION");
  reject(model({ input: [tensor("x", [2], 0)] }), "DATA_TYPE");
  reject(model({ input: [tensor("x", [2], 27)] }), "TYPE_VERSION");
  reject(model({ output: [tensor("y", [2], 7)] }), "TYPE_MISMATCH");
  reject(model({ input: [tensor("x", [2], 8)], node: [node("Relu", ["x"])] }), "UNSUPPORTED_TYPE");
});

test("types propagate through intermediate results and shared type variables", () => {
  reject(model({
    input: [tensor("x"), tensor("z", [2], 7)],
    node: [node("Relu", ["x"], ["r"]), node("Add", ["r", "z"])],
  }), "TYPE_MISMATCH");
  reject(model({ node: [node("Cast", ["x"], ["y"], { attribute: [attr("to", 7)] })] }), "TYPE_MISMATCH");
  reject(model({ node: [node("Constant", [], ["y"], { attribute: [{ name: "value_ints", type: "INTS", ints: [1, 2] }] })] }), "TYPE_MISMATCH");
});

test("batch and broadcast shape checks include Gemm opset 29", () => {
  const product = {
    input: [tensor("x", [2, 3, 4]), tensor("w", [4, 5])],
    output: [tensor("y", [2, 3, 5])], node: [node("MatMul", ["x", "w"])],
  };
  checkModel(model(product));
  product.node[0].opType = "Gemm";
  reject(model(product), "SHAPE_MISMATCH");
  checkModel(model(product, { irVersion: 14, opsetImport: [{ version: 29 }] }));
  reject(model({ input: [tensor("x", [2, 3]), tensor("w", [2, 4])], node: [node("MatMul", ["x", "w"])] }), "SHAPE_MISMATCH");
  reject(model({ input: [tensor("x", [2]), tensor("w", [3])], node: [node("Add", ["x", "w"])] }), "SHAPE_MISMATCH");
  reject(model({ node: [node("Transpose", ["x"], ["y"], { attribute: [{ name: "perm", type: "INTS", ints: [2] }] })] }), "SHAPE_MISMATCH");
});

test("storage checks apply to typed, packed, raw, segmented and external tensors", () => {
  const init = (overrides) => model({ initializer: [{ name: "w", dataType: 1, dims: [2], ...overrides }] });
  checkModel(init({ rawData: "AAAAAAAAAAA=" }));
  checkModel(init({ dims: [0] }));
  checkModel(init({ dataType: 21, dims: [3], rawData: "EgM=" }));
  checkModel(init({ segment: { begin: 1, end: 2 }, floatData: [2] }));
  checkModel(init({ dataLocation: "EXTERNAL", externalData: [{ key: "location", value: "weights.bin" }, { key: "length", value: "8" }] }));
  reject(init({ rawData: "AAAA" }), "TENSOR_SIZE");
  reject(init({ floatData: [1], rawData: "AAAA" }), "TENSOR_STORAGE");
  reject(init({ int32Data: [1, 2] }), "TENSOR_STORAGE");
  reject(init({ floatData: [1, 2, 3] }), "TENSOR_SIZE");
  reject(init({ dims: [0], floatData: [0] }), "TENSOR_STORAGE");
  reject(init({ segment: { begin: 2, end: 3 }, floatData: [2] }), "TENSOR_SEGMENT");
  reject(init({ dataLocation: "EXTERNAL", externalData: [{ key: "location", value: "../weights.bin" }] }), "EXTERNAL_DATA");
  reject(init({ dataLocation: "EXTERNAL", externalData: [{ key: "location", value: "w" }, { key: "offset", value: "-5" }] }), "EXTERNAL_DATA");
  reject(init({ dims: ["9223372036854775807", 2] }), "TENSOR_SIZE");
});

test("validates sparse coordinates, ascending order and bounds", () => {
  const sparse = (data) => model({ sparseInitializer: [{
    dims: [2, 3], values: { name: "w", dataType: 1, dims: [2], floatData: [1, 2] },
    indices: { dataType: 7, dims: [2, 2], int64Data: data },
  }] });
  checkModel(sparse([0, 2, 1, 0]));
  reject(sparse([0, 2, 0, 2]), "SPARSE_INDICES");
  reject(sparse([0, 2, 1, 3]), "SPARSE_INDICES");
});

test("nested graphs capture earlier values and define their own outputs", () => {
  const branch = name => ({
    name, type: "GRAPH", g: { name, output: [{ name: "tmp" }], node: [node("Identity", ["x"], ["tmp"])] },
  });
  const m = model({
    input: [tensor("x"), tensor("cond", [], 9)],
    node: [node("If", ["cond"], ["y"], { attribute: [branch("then_branch"), branch("else_branch")] })],
  });
  checkModel(m);
  const g = m.graph.node[0].attribute[0].g;
  g.node[0].input[0] = "y";
  reject(m, "UNDEFINED_INPUT");
  g.node[0].input[0] = "x";
  g.node[0].output[0] = "x";
  reject(m, "DUPLICATE_VALUE", "UNDEFINED_OUTPUT");
});

test("function bodies use private scopes and detect recursive calls through subgraphs", () => {
  const custom = { domain: "demo" };
  const opsetImport = [{ version: 18 }, { ...custom, version: 1 }];
  const call = node("Activate", ["x"], ["y"], custom);
  const fn = { name: "Activate", ...custom, input: ["x"], output: ["y"], opsetImport, node: [node("Relu", ["x"])] };
  const build = body => model({ node: [call] }, { opsetImport, functions: [{ ...fn, node: body }] });
  checkModel(build(fn.node));
  reject(build([node("Relu", ["unknown"])]), "UNDEFINED_INPUT");
  reject(build([call]), "FUNCTION_CYCLE");
  reject(build([node("If", ["x"], ["y"], { attribute: ["then_branch", "else_branch"].map(name => ({
    name, type: "GRAPH", g: { name, node: [call], output: [{ name: "y" }] },
  })) })]), "FUNCTION_CYCLE");
  reject(model({ node: [call] }, { opsetImport, functions: [fn, fn] }), "DUPLICATE_FUNCTION");
});

test("typed storage respects element ranges and boolean bytes", () => {
  const init = (dataType, data) => model({ initializer: [{ name: "w", dataType, ...data }] });
  for (const [id, low, high] of [[2, 0, 255], [3, -128, 127], [4, 0, 65535], [5, -32768, 32767], [9, 0, 1], [10, 0, 65535]]) {
    checkModel(init(id, { int32Data: [low] }));
    checkModel(init(id, { int32Data: [high] }));
    reject(init(id, { int32Data: [low - 1] }), "TENSOR_RANGE");
    reject(init(id, { int32Data: [high + 1] }), "TENSOR_RANGE");
  }
  reject(init(12, { uint64Data: ["4294967296"] }), "TENSOR_RANGE");
  reject(init(9, { rawData: "Ag==" }), "TENSOR_RANGE");
  reject(init(8, { stringData: ["/w=="] }), "TENSOR_STORAGE");
});

test("nested inputs and initializers cannot shadow outer values", () => {
  const body = { name: "branch", output: [{ name: "tmp" }], node: [node("Identity", ["x"], ["tmp"])] };
  const conditional = overrides => model({
    input: [tensor("x"), tensor("cond", [], 9)],
    node: [node("If", ["cond"], ["y"], { attribute: [
      { name: "then_branch", type: "GRAPH", g: { ...body, ...overrides } },
      { name: "else_branch", type: "GRAPH", g: body },
    ] })],
  });
  reject(conditional({ input: [{ name: "x" }] }), "SHADOWED_VALUE", "BRANCH_SIGNATURE");
  reject(conditional({ initializer: [{ name: "x", dataType: 1, floatData: [1] }] }), "SHADOWED_VALUE");
  reject(conditional({ input: [{ name: "b" }], initializer: [{ name: "b", dataType: 1, floatData: [1] }] }), "INITIALIZER_INPUT");
  reject(conditional({ output: [] }), "BRANCH_SIGNATURE");
  reject(conditional({ node: [node("Identity", ["cond"], ["tmp"])] }), "TYPE_MISMATCH");
  checkModel(conditional({ node: [node("Identity", ["x"], ["y"])], output: [{ name: "y" }] }));
});

test("control flow checks state inputs, conditions and scan counts", () => {
  const body = { name: "body", input: [{ name: "item" }], output: [{ name: "item" }] };
  const subgraph = { name: "body", type: "GRAPH", g: body };
  const scan = (n, extras = []) => model({
    node: [node("Scan", ["x"], ["y"], { attribute: [attr("num_scan_inputs", n), subgraph, ...extras] })],
  });
  checkModel(scan(1));
  reject(scan(0), "SCAN_SIGNATURE");
  reject(scan(2), "SCAN_SIGNATURE");
  reject(scan(1, [{ name: "scan_input_directions", type: "INTS", ints: [0, 1] }]), "SCAN_SIGNATURE");
  reject(model({ node: [node("Loop", ["", "", "x"], ["y"], { attribute: [subgraph] })] }), "LOOP_SIGNATURE");
});

test("function imports must resolve to a compatible schema", () => {
  const fn = {
    domain: "local", name: "Clipper", input: ["x"], output: ["z"], node: [node("Clip", ["x"], ["z"])],
    opsetImport: [{ version: 10 }],
  };
  reject(model({}, { functions: [fn] }), "OPSET_CONFLICT");
  fn.opsetImport[0].version = 14;
  checkModel(model({}, { functions: [fn] }));
});

test("Reshape checks constant shapes and leaves overridable inputs dynamic", () => {
  const input = [tensor("x", [2, 3])];
  const reshape = (target, provided = input) => model({
    input: provided, output: [tensor("y", [3, 2])],
    initializer: [{ name: "target", dataType: 7, dims: [2], int64Data: target }],
    node: [node("Reshape", ["x", "target"])],
  });
  checkModel(reshape([-1, 2]));
  reject(reshape([3, 3]), "SHAPE_MISMATCH");
  reject(reshape([-1, -1]), "SHAPE_MISMATCH");
  reject(reshape([4, -1]), "SHAPE_MISMATCH");
  checkModel(reshape([2, 3], [...input, tensor("target", [2], 7)]));
  const raw = reshape([3, 2]);
  raw.graph.initializer[0].int64Data = [];
  raw.graph.initializer[0].rawData = Uint8Array.from([3, ...Array(7).fill(0), 2, ...Array(7).fill(0)]);
  checkModel(raw);
  raw.graph.initializer[0].rawData[0] = 6;
  reject(raw, "SHAPE_MISMATCH");
  reject(model({
    input, output: [tensor("y", [3, 2])], node: [
      node("Constant", [], ["s"], { attribute: [{ name: "value_ints", type: "INTS", ints: [3, 3] }] }),
      node("Reshape", ["x", "s"]),
    ],
  }), "SHAPE_MISMATCH");
});

test("Gather uses the index tensor rank and the selected source axis", () => {
  const gather = axis => model({
    input: [tensor("x", [2, 3]), tensor("idx", [4], 7)], output: [tensor("y", [2, 4])],
    node: [node("Gather", ["x", "idx"], ["y"], { attribute: [attr("axis", axis)] })],
  });
  checkModel(gather(-1));
  reject(gather(0), "SHAPE_MISMATCH");
  reject(gather(2), "SHAPE_MISMATCH");
});
