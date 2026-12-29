import assert from "node:assert/strict";
import test from "node:test";
import { ModelProto } from "onnx-typescript/proto";
import { createRuntimeSession } from "../dist/runtime.js";
import { Tensor } from "../dist/tensor.js";
import { ModelValidationError } from "../dist/validate.js";

function identity(elemType = 1) {
  const value = name => ({ name, type: { tensorType: { elemType, shape: { dim: [{ dimValue: 2 }] } } } });
  return ModelProto.fromJson({
    irVersion: 9, opsetImport: [{ version: 18 }],
    graph: {
      name: "identity", input: [value("x")], output: [value("y")],
      node: [{ opType: "Identity", input: ["x"], output: ["y"] }],
    },
  });
}

function provider(run) {
  const events = [];
  class RuntimeTensor {
    constructor(type, data, dims) { Object.assign(this, { type, data, dims }); }
    dispose() { events.push("dispose"); }
  }
  const InferenceSession = {
    async create(bytes, options) {
      events.push({ graph: ModelProto.decode(bytes).graph.name, options });
      return {
        inputNames: ["x"], outputNames: ["y"], run,
        async release() { events.push("release"); },
      };
    },
  };
  return { Tensor: RuntimeTensor, InferenceSession, events };
}

test("runtime validates before handing model bytes and options to the provider", async () => {
  const runtime = provider(({ x }) => ({ y: x }));
  await assert.rejects(createRuntimeSession(ModelProto.create(), runtime), ModelValidationError);
  assert.deepEqual(runtime.events, []);
  const options = { executionProviders: ["cpu"] };
  const session = await createRuntimeSession(identity(), runtime, options);
  assert.deepEqual(runtime.events, [{ graph: "identity", options }]);
  assert.deepEqual(session.inputNames, ["x"]);
  assert.deepEqual(session.outputNames, ["y"]);
  const x = new Tensor("float32", [2, 3], [2]);
  const { y } = await session.run({ x });
  assert.deepEqual(y, x);
  assert.notEqual(y.data, x.data);
  await session.release();
  await session.release();
  assert.deepEqual(runtime.events.slice(1), ["dispose", "release"]);
  await assert.rejects(session.run({ x }), /released/);
});

test("runtime uses binary16 storage and awaits asynchronous output data before release", async () => {
  const runtime = provider(({ x }) => {
    assert.deepEqual(x.data, Uint16Array.of(0x3c00, 0xc000));
    return { y: {
      type: "float16", dims: [2],
      get data() { throw new Error("requires download"); },
      async getData() { runtime.events.push("download"); return x.data; },
      dispose() { runtime.events.push("output disposed"); },
    } };
  });
  const bytes = ModelProto.encode(identity(10));
  const session = await createRuntimeSession(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), runtime);
  const x = new Tensor("float16", [1, -2], [2]);
  const pending = session.run({ x });
  await session.release();
  assert.deepEqual(await pending, { y: x });
  assert.deepEqual(runtime.events.slice(1), ["download", "dispose", "output disposed", "release"]);
});

test("runtime preserves 64-bit inputs and disposes temporary tensors on failures", async () => {
  const runtime = provider(async ({ x }) => {
    assert.equal(x.data[0], 9007199254740993n);
    throw new Error("Provider failure");
  });
  const session = await createRuntimeSession(ModelProto.encode(identity(7)), runtime);
  const x = new Tensor("int64", [9007199254740993n, -4n], [2]);
  await assert.rejects(session.run({ unknown: x }), /Unknown input/);
  await assert.rejects(session.run({ x: {} }), /must be a Tensor/);
  await assert.rejects(session.run({ x: new Tensor("bfloat16", [1, 2], [2]) }), /bfloat16/);
  await assert.rejects(session.run({ x }), /Provider failure/);
  await session.release();
  assert.deepEqual(runtime.events.slice(1), ["dispose", "release"]);
});

test("runtime rejects missing outputs and unsupported result types", async () => {
  for (const [result, message] of [
    [{}, /Missing runtime output/],
    [{ y: { type: "uint4", dims: [2], data: Uint8Array.of(0x12) } }, /Unsupported tensor/],
  ]) {
    const runtime = provider(() => result);
    const session = await createRuntimeSession(identity(), runtime);
    await assert.rejects(session.run({ x: new Tensor("float32", [0, 1], [2]) }), message);
    await session.release();
    assert.deepEqual(runtime.events.slice(1), ["dispose", "release"]);
  }
});

test("native providers receive binary16 words even when JavaScript reinterprets the storage", async () => {
  const runtime = provider(({ x }) => {
    assert.deepEqual(x.data, Uint16Array.of(0x3c00, 0xc000));
    return { y: x };
  });
  runtime.listSupportedBackends = () => [];
  runtime.Tensor = class extends runtime.Tensor {
    constructor(type, words, dims) {
      assert.ok(words instanceof Uint16Array);
      super(type, Float32Array.of(1, -2), dims);
    }
  };
  const session = await createRuntimeSession(identity(10), runtime);
  const x = new Tensor("float16", [1, -2], [2]);
  assert.deepEqual(await session.run({ x }), { y: x });
  await session.release();
});
