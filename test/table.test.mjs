import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createSession, createTableFeeds, modelFromJson } from "onnx-typescript";

const bytes = readFileSync(new URL("../examples/classifier.onnx", import.meta.url));
const input = (name, elemType, dims = ["rows"]) => ({ name, type: { tensorType: {
  elemType, shape: { dim: dims.map(v => typeof v === "number" ? { dimValue: v } : { dimParam: v }) },
} } });
const graph = (...inputs) => modelFromJson({ graph: { name: "test", input: inputs } });

function table(columns, n) {
  return {
    numRows: n,
    schema: { fields: columns.map(([name, type]) => ({ name, type })) },
    getChildAt(i) { return { length: n, get: j => columns[i][2][j] }; },
  };
}

test("project records and Arrow columns into the original Python classifier", () => {
  const columns = { features: ["weight", "price"] };
  const feeds = createTableFeeds(bytes, { columns });
  columns.features.reverse();
  const session = createSession(bytes);
  const batch = table([
    ["price", "int32", [1, 2]], ["unused", { kind: "timestamp" }, []], ["weight", "int64", [2n, 0n]],
  ], 2);
  const touched = [];
  const get = batch.getChildAt;
  batch.getChildAt = i => { touched.push(i); return get(i); };
  for (const data of [batch, [{ price: 1, weight: 2 }, { price: 2, weight: 0 }]]) {
    const tensors = feeds(data);
    assert.deepEqual(tensors.features.dims, [2, 2]);
    assert.deepEqual(tensors.features.data, Float32Array.of(2, 1, 0, 2));
    assert.deepEqual([...session.run(tensors).label.data], [0n, 1n]);
  }
  assert.deepEqual(touched, [2, 0]);
  assert.deepEqual(session.run(feeds([])).probabilities.dims, [0, 2]);
  assert.deepEqual(feeds(table([["weight", "int32"], ["price", "float64"]], 0)).features.dims, [0, 2]);
});

test("mixed tensors preserve int64, uint64, strings, booleans and fixed batch sizes", () => {
  const model = graph(input("id", 7), input("unsigned", 13), input("city", 8, [1, 1]),
    input("ok", 9), input("__proto__", 11, ["batch", 1]));
  const feeds = createTableFeeds(model);
  const row = { id: 9007199254740993n, unsigned: 18446744073709551615n, city: "東京", ok: true, ["__proto__"]: 0.5 };
  const result = feeds([row]);
  assert.deepEqual(result.id.data, BigInt64Array.of(row.id));
  assert.deepEqual(result.unsigned.data, BigUint64Array.of(row.unsigned));
  assert.deepEqual(result.city.data, [row.city]);
  assert.deepEqual(result.city.dims, [1, 1]);
  assert.deepEqual(result.ok.data, Uint8Array.of(1));
  assert.deepEqual(result.__proto__.data, Float64Array.of(0.5));
  assert.throws(() => feeds([row, row]), /expects 1 rows/);
  assert.throws(() => feeds([{ ...row, unsigned: -1n }]), /exceeds uint64/);
  assert.throws(() => feeds([{ ...row, id: 1.5 }]), /int64/);
  assert.throws(() => feeds([{ ...row, city: false }]), /string/);
  assert.throws(() => feeds([{ ...row, ok: 2 }]), /bool/);
  assert.throws(() => feeds([{ ...row, id: null }]), /int64/);
});

test("null substitution is opt-in and restricted to floating point", () => {
  for (const [type, unsafe] of [[1, 16777217], [10, 2049], [11, 9007199254740993n], [16, 257]]) {
    const model = graph(input("x", type));
    const strict = createTableFeeds(model);
    for (const value of [null, undefined, NaN, unsafe, Infinity, "0", false]) {
      assert.throws(() => strict([{ x: value }]), /column "x" at row 0/);
    }
    const impute = createTableFeeds(model, { nulls: "nan" });
    const values = impute([{ x: null }, { x: NaN }, { x: 1n }]).x.data;
    assert.ok(Number.isNaN(values[0]) && Number.isNaN(values[1]));
    assert.equal(values[2], 1);
    assert.throws(() => impute([{}]), /Missing column/);
  }
  assert.throws(() => createTableFeeds(graph(input("id", 7)), { nulls: "nan" })([{ id: null }]), /int64/);
});

test("reject ambiguous, incomplete and unsupported bindings before scoring", () => {
  assert.throws(() => createTableFeeds(bytes), /width/);
  assert.throws(() => createTableFeeds(graph(input("v", 1)), { columns: { v: ["x", "y"] } }), /width/);
  assert.throws(() => createTableFeeds(graph(input("v", 1)), { columns: { w: ["x"] } }), /Unknown graph/);
  for (const columns of [null, [], "x", { v: [] }, { v: [""] }, { v: Array(1) }]) {
    assert.throws(() => createTableFeeds(graph(input("v", 1)), { columns }), /column/);
  }
  assert.throws(() => createTableFeeds(bytes, { nulls: "zero" }), /null/);
  assert.throws(() => createTableFeeds(modelFromJson({})), /graph/);
  assert.throws(() => createTableFeeds(graph(input("x", 1), input("x", 11))), /unique/);
  assert.throws(() => createTableFeeds(graph(input("x", 11, [1, 1, 1]))), /vector or matrix/);
  const bind = createTableFeeds(graph(input("x", 11)));
  assert.throws(() => bind([{ x: 1 }, Object.create({ x: 2 })]), /row 1/);
  assert.throws(() => bind({}), /records/);
  assert.throws(() => bind(table([["y", "float32"]], 0)), /Missing Arrow/);
  assert.throws(() => bind(table([["x", "float32"], ["x", "int64"]], 0)), /Duplicate/);
  assert.throws(() => bind(table([["x", { kind: "decimal" }]], 0)), /Unsupported Arrow/);
  assert.throws(() => bind({ ...table([["x", "int32"]], 2), getChildAt: () => null }), /Invalid Arrow/);
  assert.throws(() => bind(table([["x", "float32"]], 2 ** 31)), /size limit/);
});

test("leave graph inputs with a default initializer to the session", () => {
  const model = modelFromJson({ graph: {
    input: [input("x", 1), input("scale", 1, [])],
    initializer: [{ name: "scale", dataType: 1, floatData: [3] }],
  } });
  assert.deepEqual(Object.keys(createTableFeeds(model)([{ x: 2 }])), ["x"]);
  assert.throws(() => createTableFeeds(model, { columns: { scale: ["other"] } }), /Unknown graph input/);
});

test("run-end encoded features keep the tensor's logical row count", () => {
  const feeds = createTableFeeds(bytes, { columns: { features: ["weight", "price"] } });
  const runs = { kind: "runEndEncoded", fields: [{ type: "int16", nullable: false }, { type: "int64" }] };
  const batch = table([["price", "int32", [1, 2, 1]], ["weight", runs, [2n, 2n, 0n]]], 3);
  assert.deepEqual(feeds(batch).features.data, Float32Array.of(2, 1, 2, 2, 0, 1));
  runs.fields[1].type = { kind: "decimal", scale: 2 };
  assert.throws(() => feeds(batch), /Unsupported Arrow type/);
});
