import assert from "node:assert/strict";
import test from "node:test";
import { TensorProto } from "onnx-typescript/proto";
import { Tensor, dataType, dataTypeId, elementCount, tensorFromProto, tensorToProto } from "../dist/tensor.js";

test("rank-zero scalars and zero-sized dimensions have different element counts", () => {
  assert.equal(elementCount([]), 1);
  assert.equal(elementCount([2, 0, 3]), 0);
  assert.equal(elementCount([Number.MAX_SAFE_INTEGER, 4, 0]), 0);
  for (const dims of [[-1], [0, -1], [Infinity], [2.5], [2 ** 53], [2 ** 30, 2 ** 23]]) {
    assert.throws(() => elementCount(dims), RangeError);
  }
  for (const tensor of [new Tensor("float32", [42], []), new Tensor("uint8", [], [2, 0, 3])]) {
    assert.deepEqual(tensorFromProto(tensorToProto(tensor)), tensor);
  }
  assert.throws(() => new Tensor("float32", [], []), /Expected 1/);
  assert.throws(() => new Tensor("float32", [1, 2], [1]), /Expected 1/);
});

test("tensor storage is independent of constructor inputs and serialized bytes", () => {
  const dims = [2], data = Buffer.from([1, 2]);
  const tensor = new Tensor("uint8", data, dims);
  dims[0] = 7;
  data.fill(5);
  assert.deepEqual(tensor.dims, [2]);
  assert.deepEqual(tensor.data, Uint8Array.of(1, 2));
  assert.throws(() => tensor.dims.push(1), TypeError);
  const proto = tensorToProto(tensor, "values");
  const decoded = tensorFromProto(proto);
  proto.rawData.fill(3);
  assert.deepEqual(tensor.data, Uint8Array.of(1, 2));
  assert.deepEqual(decoded, tensor);
});

test("decoded Python ONNX 1.24 numpy_helper tensors keep exact values", () => {
  const fixtures = [
    ["0802080210014205696e7075744a100000a03f000060c00000807f00000080",
      "float32", [1.25, -3.5, Infinity, -0], [2, 2]],
    ["080310074205696e7075744a180000000000000080ffffffffffffdfffffffffffffffff7f",
      "int64", [-(1n << 63n), -9007199254740993n, (1n << 63n) - 1n], [3]],
    ["0802100d4205696e7075744a10ffffffffffffffff0100000000002000",
      "uint64", [(1n << 64n) - 1n, 9007199254740993n], [2]],
    ["080310083204f09fa7aa3206e69db1e4baac32004205696e707574",
      "string", ["🧪", "東京", ""], [3]],
  ];
  for (const [hex, type, values, dims] of fixtures) {
    const proto = TensorProto.decode(Buffer.from(hex, "hex"));
    const tensor = tensorFromProto(proto);
    assert.deepEqual(tensor, new Tensor(type, values, dims));
    assert.deepEqual([...TensorProto.encode(tensorToProto(tensor, "input"))], [...Buffer.from(hex, "hex")]);
  }
});

test("typed storage, protobuf round-trip and unaligned little-endian raw data", () => {
  const examples = [
    [1, "float32", "floatData", [1.25, -Infinity]],
    [2, "uint8", "int32Data", [0, 255]],
    [3, "int8", "int32Data", [-128, 127]],
    [4, "uint16", "int32Data", [0, 65535]],
    [5, "int16", "int32Data", [-32768, 32767]],
    [6, "int32", "int32Data", [-(2 ** 31), 2 ** 31 - 1]],
    [7, "int64", "int64Data", [-(1n << 63n), (1n << 63n) - 1n]],
    [9, "bool", "int32Data", [0, 1]],
    [10, "float16", "int32Data", [0x3c00, 0xc000], [1, -2]],
    [11, "float64", "doubleData", [Number.MIN_VALUE, Number.MAX_VALUE]],
    [12, "uint32", "uint64Data", [0n, 4294967295n], [0, 4294967295]],
    [13, "uint64", "uint64Data", [0n, (1n << 64n) - 1n]],
    [16, "bfloat16", "int32Data", [0x3f80, 0xc000], [1, -2]],
  ];
  for (const [id, type, field, stored, expected = stored] of examples) {
    assert.equal(dataType(id), type);
    assert.equal(dataTypeId(type), id);
    const typed = TensorProto.create({ dataType: id, [field]: stored, dims: [2n] });
    const tensor = tensorFromProto(TensorProto.decode(TensorProto.encode(typed)));
    assert.deepEqual([...tensor.data], expected, type);
    const raw = tensorToProto(tensor);
    const bytes = new Uint8Array(raw.rawData.length + 2);
    bytes.set(raw.rawData, 1);
    raw.rawData = bytes.subarray(1, -1);
    assert.deepEqual(tensorFromProto(raw), tensor, type);
  }
  assert.deepEqual(new Tensor("bool", [false, true], [2]).data, Uint8Array.of(0, 1));
});

test("float16 and bfloat16 round ties to even and retain special values", () => {
  const values = [-0, Infinity, -Infinity, NaN];
  for (const [type, step, subnormal] of [["float16", 2 ** -10, 2 ** -24], ["bfloat16", 2 ** -7, 2 ** -133]]) {
    const nearTie = [1 + step / 2, 1 + step / 2 + Number.EPSILON, 1 + 1.5 * step];
    const tensor = new Tensor(type, [...values, ...nearTie, subnormal / 2, -subnormal, 1.5 * subnormal], [10]);
    assert.deepEqual([...tensor.data], [...values, 1, 1 + step, 1 + 2 * step, 0, -subnormal, 2 * subnormal]);
    assert.deepEqual(tensorFromProto(tensorToProto(tensor)), tensor);
  }
  assert.deepEqual([...new Tensor("float16", [65504, 65519, 65520], [3]).data], [65504, 65504, Infinity]);
});

test("reject invalid input values before typed array coercion loses information", () => {
  for (const [type, value] of [
    ["int8", -129], ["uint8", 256], ["int16", 32768], ["uint16", -1],
    ["uint32", 4294967296n], ["int32", 0.5], ["int32", NaN], ["uint64", -1n],
    ["uint64", 1n << 64n], ["int64", 1n << 63n], ["int64", 2 ** 53], ["int64", 2.5],
    ["float32", "42"], ["bool", 2], ["string", 3], ["string", "\ud800"], ["constructor", 0],
  ]) {
    assert.throws(() => new Tensor(type, [value], []), undefined, type);
  }
  assert.throws(() => dataType(0), /Unsupported/);
  assert.throws(() => dataType(14), /Unsupported/);
});

test("malformed, conflicting and unresolved protobuf storage fails explicitly", () => {
  const decode = values => tensorFromProto(TensorProto.create({ dataType: 1, ...values }));
  assert.throws(() => decode({ rawData: new Uint8Array(3) }), /4 raw bytes/);
  assert.throws(() => decode({ rawData: new Uint8Array(4), floatData: [0] }), /floatData/);
  assert.throws(() => decode({ dims: [-1n] }), /dimension/);
  assert.throws(() => decode({ dims: [1n << 53n] }), /dimension/);
  assert.throws(() => decode({ dims: [1n << 40n], rawData: new Uint8Array(0) }), /raw bytes/);
  assert.throws(() => decode({ int32Data: [1] }), /int32Data/);
  assert.throws(() => decode({ dataType: 8, rawData: Uint8Array.of(65) }), /stringData/);
  assert.throws(() => decode({ dataType: 8, stringData: [Uint8Array.of(0xff)] }), TypeError);
  assert.throws(() => decode({ dataType: 9, rawData: Uint8Array.of(255) }), /boolean/);
  assert.throws(() => decode({ dataType: 10, int32Data: [65536] }), /float16 bits/);
  assert.throws(() => decode({ dataLocation: 1 }), /external/);
  assert.throws(() => decode({ segment: { begin: 0n, end: 1n } }), /Segmented/);
});

test("serialized tensors keep their validated length and boolean representation", () => {
  const strings = new Tensor("string", ["one"], [1]);
  strings.data.push("two");
  assert.throws(() => tensorToProto(strings), /length changed/);
  const bits = new Tensor("bool", [true], []);
  bits.data[0] = 2;
  assert.throws(() => tensorToProto(bits), /bool storage/);
});
