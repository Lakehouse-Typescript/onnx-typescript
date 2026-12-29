import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  Tensor, createSession, runModel, inspectModel, modelFromJson, encodeModel, validateModel,
  ModelValidationError, ExecutionError, supportedOperators,
} from "onnx-typescript";

const file = readFileSync(new URL("../examples/classifier.onnx", import.meta.url));
const f = (values, dims = [values.length]) => new Tensor("float32", values, dims);
const value = (name, dims = [], elemType = 1) => ({
  name, type: { tensorType: { elemType, shape: { dim: dims.map(n =>
    n === null ? {} : typeof n === "string" ? { dimParam: n } : { dimValue: n }) } } },
});
const model = (graph, other = {}) => modelFromJson({
  irVersion: 10, opsetImport: [{ version: 18 }], graph: { name: "g", ...graph }, ...other,
});
const node = (opType, input, output, attribute = []) => ({ opType, input, output, attribute });
const int = (name, i) => ({ name, type: "INT", i });
const graphAttr = (name, g) => ({ name, type: "GRAPH", g });

test("CPU results match the ONNX ReferenceEvaluator, including on a second batch", () => {
  const session = createSession(file);
  const features = f([2, 1, 0, 2], [2, 2]);
  const expected = [0.880797, 0.11920292, 0.01798621, 0.98201376];
  const { probabilities, label } = session.run({ features });
  assert.deepEqual(session.inputNames, ["features"]);
  assert.deepEqual(session.outputNames, ["probabilities", "label"]);
  assert.deepEqual([...label.data], [0n, 1n]);
  assert.deepEqual(probabilities.dims, [2, 2]);
  expected.forEach((p, i) => assert.ok(Math.abs(probabilities.data[i] - p) < 1e-6));
  assert.deepEqual(session.run({ features }, ["scores"]), { scores: f([1, -1, -2, 2], [2, 2]) });
  const other = session.run({ features: f([5, 5], [1, 2]) });
  assert.deepEqual(other.probabilities, f([0.5, 0.5], [1, 2]));
  assert.deepEqual(runModel(file, { features }), { probabilities, label });
});

test("shape, dtype and value bindings are checked on each run", () => {
  const session = createSession(file);
  assert.throws(() => session.run(), /features/);
  assert.throws(() => session.run({ missing: f([1]) }), /Unknown input/);
  assert.throws(() => session.run({ features: f([1, 2]) }), /rank/);
  assert.throws(() => session.run({ features: f([1], [1, 1]) }), /dimension 1/);
  assert.throws(() => session.run({ features: new Tensor("int32", [1, 2], [1, 2]) }), /expects float32/);
  assert.throws(() => session.run({ features: f([1, 2], [1, 2]) }, ["unknown"]), /unknown/);
  const shared = model({
    input: [value("a", ["N"]), value("b", ["N"])], output: [value("b", ["N"])],
  });
  assert.throws(() => runModel(shared, { a: f([1]), b: f([2, 3]) }), /dimension 0 \(N\)/);
  assert.throws(() => createSession(model({ output: [value("absent")] })), ModelValidationError);
});

test("default inputs are overridable and returned tensors cannot mutate cached weights", () => {
  const m = model({
    input: [value("weight", [1])], output: [value("weight", [1])],
    initializer: [{ name: "weight", dataType: 1, dims: [1], floatData: [7] }],
  });
  assert.equal(inspectModel(m).graph.inputs[0].hasDefault, true);
  const s = createSession(m);
  s.run().weight.data[0] = 10;
  assert.deepEqual(s.run({ weight: f([3]) }).weight, f([3]));
  assert.deepEqual(s.run().weight, f([7]));
});

test("external tensors resolve byte ranges from an explicit map", () => {
  const m = model({
    initializer: [{ name: "w", dataType: 1, dims: [2], dataLocation: "EXTERNAL",
      externalData: [{ key: "location", value: "w.bin" }, { key: "offset", value: "3" }, { key: "length", value: "8" }] }],
    output: [value("w", [2])],
  });
  const data = new Uint8Array(12);
  new DataView(data.buffer).setFloat32(3, 1.25, true);
  new DataView(data.buffer).setFloat32(7, 2.5, true);
  assert.throws(() => runModel(m), /w.bin/);
  assert.throws(() => runModel(m, {}, { externalData: { "w.bin": data.slice(1, 9) } }), /exceeds/);
  assert.deepEqual(runModel(m, {}, { externalData: { "w.bin": data } }).w, f([1.25, 2.5]));
  assert.equal(m.graph.initializer[0].rawData, undefined);
});

test("sparse initializers accept coordinate indices and empty values", () => {
  const m = model({
    sparseInitializer: [
      { dims: [2, 2], values: { name: "s", dataType: 1, dims: [2], floatData: [2, 3] },
        indices: { dataType: 7, dims: [2, 2], int64Data: [0, 1, 1, 0] } },
      { dims: [2], values: { name: "empty", dataType: 1, dims: [0] } },
    ], output: [value("s", [2, 2]), value("empty", [2])],
  });
  assert.deepEqual(runModel(m), { s: f([0, 2, 3, 0], [2, 2]), empty: f([0, 0]) });
});

test("If branches see outer values and only the selected branch runs", () => {
  const branch = op => ({ name: op, output: [value("result")], node: [node(op, ["x"], ["result"])] });
  const m = model({
    input: [value("cond", [], 9), value("x")], output: [value("y")],
    node: [node("If", ["cond"], ["y"], [graphAttr("then_branch", branch("Neg")), graphAttr("else_branch", branch("Identity"))])],
  });
  const session = createSession(encodeModel(m));
  for (const cond of [true, false]) {
    assert.deepEqual(session.run({ cond: new Tensor("bool", [cond], []), x: f([3], []) }).y, f([cond ? -3 : 3], []));
  }
});

test("Loop carries state, stacks scans, handles zero iterations and enforces its limit", () => {
  const body = {
    name: "body", input: [value("i", [], 7), value("flag", [], 9), value("prev")],
    output: [value("flag", [], 9), value("next"), value("record")],
    node: [node("Add", ["prev", "increment"], ["next"]), node("Identity", ["next"], ["record"])],
  };
  const m = model({
    input: [value("n", [], 7), value("start"), value("increment")], output: [value("y"), value("history", [null])],
    node: [node("Loop", ["n", "", "start"], ["y", "history"], [graphAttr("body", body)])],
  });
  const run = n => createSession(m, { maxLoopIterations: 3 }).run({
    n: new Tensor("int64", [n], []), start: f([3], []), increment: f([2], []),
  });
  assert.deepEqual(run(3), { y: f([9], []), history: f([5, 7, 9]) });
  assert.deepEqual(run(0), { y: f([3], []), history: f([]) });
  assert.throws(() => run(4), /Loop exceeds/);
});

test("Scan supports reverse traversal and stacks on a non-leading axis", () => {
  const body = {
    name: "sum", input: [value("s", [2]), value("next", [2])],
    output: [value("updated", [2]), value("item", [2])],
    node: [node("Add", ["s", "next"], ["updated"]), node("Identity", ["updated"], ["item"])],
  };
  const list = name => ({ name, type: "INTS", ints: [1] });
  const m = model({
    input: [value("init", [2]), value("seq", [2, 3])],
    output: [value("final", [2]), value("out", [2, 3])],
    node: [node("Scan", ["init", "seq"], ["final", "out"], [
      int("num_scan_inputs", 1), graphAttr("body", body), list("scan_input_axes"),
      list("scan_input_directions"), list("scan_output_axes"),
    ])],
  });
  assert.deepEqual(runModel(m, { init: f([0, 0]), seq: f([1, 2, 3, 4, 5, 6], [2, 3]) }),
    { final: f([6, 15]), out: f([3, 5, 6, 6, 11, 15], [2, 3]) });
});

test("local functions bind default and supplied attributes in private scopes", () => {
  const fn = {
    name: "Leak", domain: "custom", input: ["X"], output: ["Y"], opsetImport: [{ version: 18 }],
    attributeProto: [{ name: "slope", type: "FLOAT", f: 0.5 }],
    node: [node("LeakyRelu", ["X"], ["Y"], [{ name: "alpha", type: "FLOAT", refAttrName: "slope" }])],
  };
  const m = model({
    input: [value("x")], output: [value("y")],
    node: [
      { ...node("Leak", ["x"], ["t"]), domain: "custom" },
      { ...node("Leak", ["t"], ["y"], [{ name: "slope", type: "FLOAT", f: 0.25 }]), domain: "custom" },
    ],
  }, { opsetImport: [{ version: 18 }, { domain: "custom", version: 1 }], functions: [fn] });
  assert.deepEqual(runModel(m, { x: f([-8], []) }).y, f([-1], []));
});

test("structurally valid custom operators fail with execution context", () => {
  const m = model({
    input: [value("x")], output: [value("y")],
    node: [{ ...node("Identity", ["x"], ["y"]), name: "external", domain: "vendor" }],
  }, { opsetImport: [{ domain: "vendor", version: 1 }] });
  assert.equal(validateModel(m).warnings[0].code, "CUSTOM_OPERATOR");
  assert.throws(() => runModel(m, { x: f([1], []) }), e =>
    e instanceof ExecutionError && e.index === 0 && /external.*vendor::Identity/.test(e.message));
  assert.ok(supportedOperators.includes("Conv"));
});

test("a convolution, activation and max pool return values and flattened source indices", () => {
  const m = model({
    input: [value("x", [1, 1, 3, 3])],
    initializer: [{ name: "filter", dataType: 1, dims: [1, 1, 2, 2], floatData: [1, 0, 0, 1] }],
    node: [node("Conv", ["x", "filter", ""], ["a"]), node("Relu", ["a"], ["b"]),
      node("MaxPool", ["b"], ["y", "index"], [{ name: "kernel_shape", type: "INTS", ints: [2, 2] }])],
    output: [value("y", [1, 1, 1, 1]), value("index", [1, 1, 1, 1], 7)],
  });
  const result = runModel(m, { x: f([1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 1, 3, 3]) });
  assert.deepEqual(result.y, f([14], [1, 1, 1, 1]));
  assert.equal(result.index.data[0], 3n);
});

test("half-precision Softmax follows tensor rounding between stages", () => {
  for (const [type, id, expected] of [
    ["float16", 10, [0.090087890625, 0.2447509765625, 0.66552734375]],
    ["bfloat16", 16, [0.09033203125, 0.2451171875, 0.66796875]],
  ]) {
    const m = model({
      input: [value("x", [3], id)], output: [value("y", [3], id)], node: [node("Softmax", ["x"], ["y"])],
    });
    const x = new Tensor(type, [0, 1, 2], [3]);
    assert.deepEqual([...runModel(m, { x }).y.data], expected);
  }
});

test("the expanded log-sum-exp calculation keeps a tiny probability and allows intermediate fetches", () => {
  const m = model({
    input: [value("x", [3], 11)], output: [value("y", [1], 11)],
    node: [node("Exp", ["x"], ["e"]), node("ReduceSum", ["e"], ["s"]), node("Log", ["s"], ["y"])],
  });
  const x = new Tensor("float64", [-40, 0, -40], [3]);
  const { e, s, y } = createSession(m).run({ x }, ["e", "s", "y"]);
  assert.equal(s.data[0], 1);
  assert.equal(e.data[1], 1);
  assert.equal(y.data[0], Math.log1p(2 * Math.exp(-40)));
});

test("nested capture keeps intermediate values alive after the last direct use", () => {
  const branch = name => graphAttr(name, {
    name, node: [node("Neg", ["prior"], ["local"])], output: [value("local")],
  });
  const m = model({
    input: [value("x"), value("condition", [], 9)], output: [value("y")],
    node: [
      node("Abs", ["x"], ["prior"]), node("Relu", ["prior"], ["unused"]),
      node("If", ["condition"], ["y"], [branch("then_branch"), branch("else_branch")]),
    ],
  });
  const run = createSession(m);
  const inputs = { x: f([-3], []), condition: new Tensor("bool", [1], []) };
  assert.deepEqual(run.run(inputs).y, f([-3], []));
  assert.deepEqual(run.run(inputs, ["unused"]).unused, f([3], []));
});
