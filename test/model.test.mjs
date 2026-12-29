import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  decodeModel, encodeModel, inspectGraph, inspectModel, modelFromJson, modelFromText,
  modelToJson, modelToText, validateModel,
} from "onnx-typescript";

const file = readFileSync(new URL("../examples/classifier.onnx", import.meta.url));

test("inspect a Python-generated model, including raw weights, attributes and symbols", () => {
  const info = inspectModel(file);
  const g = info.graph;
  assert.equal(info.irVersion, 9);
  assert.deepEqual(info.opsets, [{ domain: "", version: 18 }]);
  assert.equal(info.metadata.classes, "first,second");
  assert.equal(g.parameterCount, 6);
  assert.deepEqual(g.inputs, [{ name: "features", type: "float32", shape: ["batch", 2], hasDefault: false }]);
  assert.equal(g.outputs[1].type, "int64");
  assert.deepEqual(g.operators, { MatMul: 1, Add: 1, Softmax: 1, ArgMax: 1 });
  assert.deepEqual(g.nodes[2].attributes, [{ name: "axis", type: "int", value: 1 }]);
  assert.deepEqual(g.nodes[0].outputs, ["scores"]);
  assert.equal(g.initializers[0].elements, 4);
  assert.equal("rawData" in g.initializers[0], false);
  assert.equal(JSON.parse(JSON.stringify(info)).graph.name, "pair_classifier");
  assert.deepEqual(inspectGraph(decodeModel(file).graph), g);
});

test("protobuf binary, ProtoJSON and TextFormat round-trip full 64-bit values", () => {
  const original = decodeModel(file);
  original.modelVersion = 9007199254740995n;
  const expected = modelToJson(original);
  assert.equal(inspectModel(original).modelVersion, "9007199254740995");
  for (const value of [
    decodeModel(encodeModel(original).buffer), modelFromJson(expected),
    modelFromJson(JSON.stringify(expected)), modelFromText(modelToText(original)),
  ]) {
    assert.deepEqual(modelToJson(value), expected);
    assert.equal(validateModel(value).valid, true);
  }
  assert.equal(modelFromJson({ ir_version: "9" }).irVersion, 9n);
  assert.throws(() => modelFromJson('{"irVersion":"10","ir_version":"10"}'));
});

test("unknown wire fields survive decode and malformed or oversized input fails", () => {
  const unknown = Uint8Array.of(0xa0, 0x06, 0x03);
  const bytes = new Uint8Array([...file, ...unknown]);
  assert.deepEqual(encodeModel(decodeModel(bytes)).slice(-3), unknown);
  assert.throws(() => decodeModel(file, { maxBytes: file.length - 1 }));
  assert.throws(() => decodeModel(file, { recursionLimit: 2 }));
  assert.throws(() => decodeModel(Uint8Array.of(0x3a, 0x7f, 0)));
  assert.throws(() => inspectModel(new Uint8Array()), /no graph/);
  assert.equal(validateModel(decodeModel(new Uint8Array())).valid, false);
});

test("summaries distinguish absent rank, unknown dimensions, scalars and containers", () => {
  const tensorType = { elemType: 1 };
  const m = modelFromJson({ graph: { name: "shapes", input: [
    { name: "x", type: { tensorType } },
    { name: "y", type: { tensorType: { ...tensorType, shape: { dim: [{}] } } } },
    { name: "z", type: { tensorType: { ...tensorType, shape: {} } } },
    { name: "a", type: { sequenceType: { elemType: { tensorType } } } },
  ] } });
  const { inputs } = inspectModel(m).graph;
  assert.deepEqual(inputs.map(x => x.shape), [null, [null], [], null]);
  assert.equal(inputs[3].type, "sequence<float32>");
});

test("validateModel accepts serialized sources and reports decoding errors separately", () => {
  assert.equal(validateModel(file).valid, true);
  const result = validateModel(Uint8Array.of(0x3a, 0x7f, 0));
  assert.equal(result.valid, false);
  assert.equal(result.errors[0].code, "DECODE");
});
