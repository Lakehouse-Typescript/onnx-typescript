import assert from "node:assert/strict";
import test from "node:test";
import { AttributeProto, NodeProto } from "onnx-typescript/proto";
import { executeOperator, supportedOperators } from "../dist/ops.js";
import { createKernelRegistry } from "../dist/ops/registry.js";
import { Tensor, tensorToProto } from "../dist/tensor.js";

function run(opType, inputs, attrs = {}, version = 18, outputs = 1) {
  const attribute = Object.entries(attrs).map(([name, value]) => {
    if (Array.isArray(value)) return AttributeProto.create({ name, type: 7, ints: value.map(BigInt) });
    if (typeof value === "string") return AttributeProto.create({ name, type: 3, s: new TextEncoder().encode(value) });
    if (value instanceof Tensor) return AttributeProto.create({ name, type: 4, t: tensorToProto(value) });
    if (typeof value === "bigint") return AttributeProto.create({ name, type: 2, i: value });
    return AttributeProto.create({ name, type: 1, f: value });
  });
  const node = NodeProto.create({
    opType, attribute, input: inputs.map((x, i) => x ? "x" + i : ""),
    output: Array.from({ length: outputs }, (_, i) => "y" + i),
  });
  return executeOperator(node, inputs, version);
}
const op = (...args) => run(...args)[0];
const f = (data, dims = [data.length]) => new Tensor("float32", data, dims);
const ints = (data, dims = [data.length]) => new Tensor("int64", data, dims);

test("multidirectional broadcasting preserves scalars and empty dimensions", () => {
  const a = f([1, 2], [2, 1, 1]), b = f([10, 20, 30], [1, 3]);
  assert.deepEqual(op("Add", [a, b]), f([11, 21, 31, 12, 22, 32], [2, 1, 3]));
  assert.deepEqual(op("Mul", [f([], [2, 0, 3]), b]), f([], [2, 0, 3]));
  assert.deepEqual(op("Sub", [f([2], []), f([1], [])]), f([1], []));
  assert.throws(() => op("Add", [f([1, 2]), b]), /broadcast/);
  assert.throws(() => op("Max", [a, ints([1])]), /matching/);
});

test("integer arithmetic wraps at tensor width and preserves low 64-bit digits", () => {
  const large = 2n ** 53n + 1n;
  assert.deepEqual(op("Add", [ints([large, 2n ** 63n - 1n]), ints([1])]), ints([large + 1n, -(2n ** 63n)]));
  assert.deepEqual(op("Div", [ints([-7, 7]), ints([2])]), ints([-3, 3]));
  assert.deepEqual(op("Mod", [ints([-7, 7]), ints([2, -2])]), ints([1, -1]));
  assert.deepEqual(op("Mul", [new Tensor("uint32", [0xffffffff], []), new Tensor("uint32", [0xffffffff], [])]),
    new Tensor("uint32", [1], []));
  assert.deepEqual(op("Pow", [ints([large]), ints([3])]), ints([BigInt.asIntN(64, large ** 3n)]));
  assert.deepEqual(op("Cast", [ints([large])], { to: 6n }), new Tensor("int32", [1], [1]));
  assert.deepEqual(op("Cast", [f([0, 1.9, -4.9])], { to: 7n }), ints([0, 1, -4]));
  assert.throws(() => op("Div", [ints([1]), ints([0])]), /zero/);
});

test("Where broadcasts its boolean condition and keeps string data", () => {
  const data = new Tensor("string", ["one", "two"], [2, 1]);
  const other = new Tensor("string", ["a", "b"], [2]);
  const condition = op("Greater", [ints([2, 0]), ints([1])]);
  assert.deepEqual(op("Where", [condition, data, other]), new Tensor("string", ["one", "b", "two", "b"], [2, 2]));
  assert.deepEqual(op("Clip", [f([-3, 2, 5]), undefined, f([3], [])]), f([-3, 2, 3]));
  assert.deepEqual(op("Round", [f([-2.5, -1.5, 0.5, 1.5, 2.5])]), f([-2, -2, 0, 2, 2]));
});

test("MatMul promotes vectors and broadcasts only batch dimensions", () => {
  assert.deepEqual(op("MatMul", [f([2, 3]), f([5, 6])]), f([28], []));
  const a = f([1, 2, 3, 4], [2, 1, 1, 2]), b = f([2, 1, 1, 2], [2, 2, 1]);
  assert.deepEqual(op("MatMul", [a, b]), f([4, 5, 10, 11], [2, 2, 1, 1]));
  assert.deepEqual(op("MatMul", [f([], [2, 0]), f([], [0, 3])]), f([0, 0, 0, 0, 0, 0], [2, 3]));
  assert.deepEqual(op("MatMul", [ints([2n ** 53n, 1n]), ints([1, 1])]), ints([2n ** 53n + 1n], []));
  assert.throws(() => op("MatMul", [a, f([1, 2, 3])]), /inner dimensions/);
});

test("Gemm handles transposed weights, one-way bias broadcasting and extended ranks at opset 29", () => {
  const x = f([1, 2, 3, 4], [2, 2]);
  const w = f([2, 1, 1, 0, 0, -1], [3, 2]);
  const bias = f([1, 2, 3]);
  const attrs = { transB: 1n, alpha: 2, beta: 0.5 };
  assert.deepEqual(op("Gemm", [x, w, bias], attrs), f([8.5, 3, -2.5, 20.5, 7, -6.5], [2, 3]));
  assert.deepEqual(op("Gemm", [f([1, 2]), w, bias], attrs, 29), f([8.5, 3, -2.5]));
  assert.throws(() => op("Gemm", [f([1, 2]), w, bias], attrs, 28), /rank-2/);
  assert.throws(() => op("Gemm", [x, w, x], attrs), /broadcast/);
});

test("Softmax respects opset semantics, negative axes and very small log probabilities", () => {
  const x = f([1000, 1000, 1000, 1000], [1, 2, 2]);
  assert.deepEqual(op("Softmax", [x], {}, 12), f([0.25, 0.25, 0.25, 0.25], x.dims));
  assert.deepEqual(op("Softmax", [x], {}, 13), f([0.5, 0.5, 0.5, 0.5], x.dims));
  const logs = op("LogSoftmax", [new Tensor("float64", [40, 0, 0], [3, 1])], { axis: -2n });
  assert.equal(logs.data[0], -Math.log1p(2 * Math.exp(-40)));
  assert.equal(logs.data[1], -40);
});

test("reduction axes, empty sets, composite no-op reductions and ties", () => {
  const x = f([1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2]);
  assert.deepEqual(op("ReduceMean", [x], { axes: [-1, 0], keepdims: 0n }, 13), f([3.5, 5.5]));
  assert.deepEqual(op("ReduceSum", [x, ints([-1, 0])]), f([14, 22], [1, 2, 1]));
  assert.deepEqual(op("ReduceSum", [x, ints([])], { noop_with_empty_axes: 1n }), x);
  assert.deepEqual(op("ReduceSumSquare", [f([-2, 3]), ints([])], { noop_with_empty_axes: 1n }), f([4, 9]));
  assert.deepEqual(op("ReduceMin", [f([], [2, 0]), ints([1])]), f([Infinity, Infinity], [2, 1]));
  assert.deepEqual(op("ReduceProd", [ints([], [0])]), ints([1]));
  assert.deepEqual(op("ArgMax", [f([4, 1, 4])], { select_last_index: 1n }), ints([2]));
  assert.deepEqual(op("ArgMin", [f([1, 2, 1])], { keepdims: 0n }), ints([0], []));
  assert.throws(() => op("ReduceSum", [x, ints([-1, 2])]), /Duplicate/);
});

test("shape operations preserve data order and reject ambiguous shapes", () => {
  const x = f([1, 2, 3, 4, 5, 6], [2, 3]);
  assert.deepEqual(op("Reshape", [x, ints([0, -1, 1])]), f(x.data, [2, 3, 1]));
  assert.deepEqual(op("Unsqueeze", [x, ints([-1, 0])]), f(x.data, [1, 2, 3, 1]));
  assert.deepEqual(op("Squeeze", [f(x.data, [1, 2, 3, 1])], { axes: [0, -1] }, 12), x);
  assert.deepEqual(op("Shape", [x], { start: -1n }), ints([3]));
  assert.deepEqual(op("Transpose", [x]), f([1, 4, 2, 5, 3, 6], [3, 2]));
  assert.deepEqual(op("Flatten", [x], { axis: 2n }), f(x.data, [6, 1]));
  assert.throws(() => op("Reshape", [x, ints([-1, -1])]), /at most one/);
  assert.throws(() => op("Reshape", [x, ints([0, -1])], { allowzero: 1n }), /infer/);
  assert.throws(() => op("Transpose", [x], { perm: [1, 1] }), /permutation/);
  assert.throws(() => op("Squeeze", [x, ints([1])]), /length one/);
});

test("Slice normalizes backwards bounds and Gather supports negative and scalar indices", () => {
  const x = f([1, 2, 3, 4, 5, 6], [2, 3]);
  assert.deepEqual(op("Slice", [x, ints([-1]), ints([-(2n ** 63n)]), ints([-1]), ints([-2])]), f([3, 1, 6, 4], [2, 2]));
  assert.deepEqual(op("Slice", [x], { starts: [1], ends: [3], axes: [1] }, 9), f([2, 3, 5, 6], [2, 2]));
  assert.deepEqual(op("Gather", [x, ints([-1], [])]), f([4, 5, 6]));
  assert.deepEqual(op("GatherElements", [x, ints([1, 0, -1, 0], [2, 2])], { axis: 1n }), f([2, 1, 6, 4], [2, 2]));
  assert.throws(() => op("Gather", [x, ints([2])]), /out of range/);
  assert.throws(() => op("Slice", [x, ints([1]), ints([2]), undefined, ints([0])]), /nonzero/);
});

test("Split with an uneven final chunk round-trips through Concat", () => {
  const x = f([1, 2, 3, 4, 5, 6], [2, 3]);
  const parts = run("Split", [x], { axis: -1n, num_outputs: 2n }, 18, 2);
  assert.deepEqual(parts, [f([1, 2, 4, 5], [2, 2]), f([3, 6], [2, 1])]);
  assert.deepEqual(op("Concat", [parts[0], f([], [2, 0]), parts[1]], { axis: 1n }), x);
  assert.throws(() => run("Split", [x, ints([1, 1])], { axis: 1n }, 18, 2), /entire axis/);
});

test("generated tensors enforce the output limit before allocating", () => {
  assert.deepEqual(op("ConstantOfShape", [ints([2])], { value: ints([42]) }), ints([42, 42]));
  assert.deepEqual(op("Expand", [f([1, 2]), ints([2, 1])]), f([1, 2, 1, 2], [2, 2]));
  assert.deepEqual(op("Tile", [f([1, 2], [2, 1]), ints([2, 2])]), f([1, 1, 2, 2, 1, 1, 2, 2], [4, 2]));
  assert.throws(() => op("ConstantOfShape", [ints([2 ** 32])]), /limit/);
  assert.throws(() => op("Expand", [f([1]), ints([2 ** 32])]), /limit/);
  assert.throws(() => op("constructor", []), /Unsupported operator/);
  assert.ok(Object.isFrozen(supportedOperators));
});

test("small logarithms and exponentials retain sub-ulp changes to one", () => {
  const x = new Tensor("float64", [1e-20, -0], [2]);
  assert.deepEqual(op("Log1p", [x], {}, 29), x);
  assert.deepEqual(op("Expm1", [x], {}, 29), x);
  const y = new Tensor("float64", [-40, 0, -40], [3]);
  assert.equal(op("ReduceLogSumExp", [y]).data[0], Math.log1p(2 * Math.exp(-40)));
  assert.equal(op("ReduceLogSumExp", [f([])]).data[0], -Infinity);
  assert.ok(Number.isNaN(op("ReduceLogSumExp", [f([Infinity, NaN])]).data[0]));
});

test("Range handles descending, empty and large integer sequences", () => {
  const range = (...args) => op("Range", args.map(n => ints([n], [])));
  const base = 2n ** 60n;
  assert.deepEqual(range(base + 5n, base, -2), ints([base + 5n, base + 3n, base + 1n]));
  assert.deepEqual(range(3, 5, -2), ints([]));
  assert.deepEqual(op("Range", [f([0], []), f([1], []), f([0.25], [])]), f([0, 0.25, 0.5, 0.75]));
  assert.throws(() => range(0, 1, 0), /nonzero/);
  assert.throws(() => range(0, 2 ** 32, 1), /limit/);
});

test("omitted optional inputs retain their positions", () => {
  const x = f([3], [1, 1]);
  assert.deepEqual(op("Gemm", [x, x, undefined]), f([9], [1, 1]));
  assert.throws(() => op("Gemm", [x, undefined, x]), /input 1/);
});

test("TopK and Hardmax choose lower indices on ties and preserve non-final axis order", () => {
  const x = f([3, 1, 3, 2, 1, 4], [3, 2]);
  assert.deepEqual(run("TopK", [x, ints([2])], { axis: 0n }, 18, 2),
    [f([3, 4, 3, 2], [2, 2]), ints([0, 2, 1, 1], [2, 2])]);
  assert.deepEqual(op("Hardmax", [x], { axis: 0n }), f([1, 0, 0, 0, 0, 1], [3, 2]));
  assert.deepEqual(op("TopK", [x, ints([1])], { largest: 0n }), f([1, 2, 1], [3, 1]));
  assert.throws(() => op("TopK", [x, ints([3])]), /expects one K/);
});

test("Pad crops first, supports reordered axes and preserves the fill type", () => {
  const x = f([0, 1, 2, 3]);
  assert.deepEqual(op("Pad", [x, ints([-1, 2])], { mode: "wrap" }, 25), f([1, 2, 3, 1, 2]));
  assert.deepEqual(op("Pad", [x, ints([-1, 2])], { mode: "reflect" }), f([1, 2, 3, 2, 1]));
  assert.deepEqual(op("Pad", [x, ints([-5, 2]), f([9], [])]), f([9]));
  assert.deepEqual(op("Pad", [ints([1, 2], [2, 1]), ints([1, 0]), undefined, ints([-1])], { mode: "edge" }),
    ints([1, 1, 2, 2], [2, 2]));
  assert.throws(() => op("Pad", [x, ints([0, 4])], { mode: "reflect" }), /cropped dimension/);
});

test("index tuples select slices inside each batch", () => {
  const x = ints([1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2]);
  const indices = new Tensor("int32", [-1, 0], [2, 1, 1]);
  assert.deepEqual(op("GatherND", [x, indices], { batch_dims: 1n }, 29), ints([3, 4, 5, 6], [2, 1, 2]));
  assert.throws(() => op("GatherND", [x, indices], { batch_dims: 1n }, 28), /valid index tuples/);
  assert.throws(() => op("GatherND", [x, ints([2], [1, 1])]), /bounds/);
  assert.deepEqual(op("Trilu", [x, ints([1], [])]), ints([0, 2, 0, 0, 0, 6, 0, 0], [2, 2, 2]));
  assert.deepEqual(op("OneHot", [ints([-1, 0, 2]), ints([2]), f([0, 1])], { axis: 0n }), f([0, 1, 0, 1, 0, 0], [2, 3]));
  assert.deepEqual(op("Range", [ints([0], []), ints([3]), ints([1], [])]), ints([0, 1, 2]));
});

test("ONNX function bodies may supply scalar axes and single-element fill vectors", () => {
  assert.deepEqual(op("Unsqueeze", [f([1, 2]), ints([-1], [])]), f([1, 2], [2, 1]));
  assert.deepEqual(op("Pad", [f([1, 2]), ints([0, 1]), f([-Infinity])]), f([1, 2, -Infinity]));
  assert.throws(() => op("Pad", [f([1]), ints([1, 1]), f([1, 2])]), /one matching/);
});

test("local response normalization handles even windows at channel boundaries", () => {
  const x = f([1, 2, 3, 4], [1, 2, 2]);
  const result = op("LRN", [x], { size: 2n, alpha: 2, beta: 1, bias: 1 });
  assert.deepEqual(result, f([1 / 11, 2 / 21, 3 / 10, 4 / 17], [1, 2, 2]));
  assert.throws(() => op("LRN", [x], { size: 0n }), /positive/);
});

test("Shrink preserves large integer values and thresholds around zero", () => {
  const large = 9007199254740995n;
  assert.deepEqual(op("Shrink", [ints([-large, 0n, large])], { bias: 1 }), ints([1n - large, 0n, large - 1n]));
  assert.deepEqual(op("Shrink", [f([-2, -0.5, 0, 0.5, 2])], { bias: 0.5 }), f([-1.5, 0, 0, 0, 1.5]));
});

test("dense projections preserve reduction order over dynamic batches, row biases and scalar tails", () => {
  for (const type of ["float32", "float64"]) {
    for (const n of [0, 1, 2, 3, 4, 5, 7, 8, 9, 31]) {
      for (const k of [0, 1, 7, 16]) {
        const values = (count, seed) => Array.from({ length: count }, (_, i) => Math.sin(seed + i) * 3.7);
        const a = new Tensor(type, values(6 * k, 1), [6, k]);
        const b = new Tensor(type, values(k * n, 2), [k, n]);
        const bias = new Tensor(type, values(n, 3), [1, n]);
        const expected = Array.from({ length: 6 * n }, (_, i) => {
          let sum = 0;
          for (let j = 0; j < k; j++) sum += a.data[Math.floor(i / n) * k + j] * b.data[j * n + i % n];
          return sum;
        });
        const batched = new Tensor(type, a.data, [2, 3, k]);
        assert.deepEqual(op("MatMul", [batched, b]), new Tensor(type, expected, [2, 3, n]));
        const shifted = expected.map((v, i) => -0.5 * v + 0.25 * bias.data[i % n]);
        assert.deepEqual(op("Gemm", [a, b, bias], { alpha: -0.5, beta: 0.25 }), new Tensor(type, shifted, [6, n]));
        assert.deepEqual(op("Gemm", [batched, b, bias], { alpha: -0.5, beta: 0.25 }, 29),
          new Tensor(type, shifted, [2, 3, n]));
      }
    }
  }
  const x = f([1, 2, 3, 4, 5, 6], [2, 3]);
  const weights = f([1, 0, 0, 1, 1, 1], [3, 2]);
  assert.deepEqual(op("Gemm", [x, weights, f([NaN, NaN])], { beta: 0 }), f([4, 5, 10, 11], [2, 2]));
  assert.deepEqual(op("Gemm", [x, weights, f([2, 7], [2, 1])]), f([6, 7, 17, 18], [2, 2]));
  assert.throws(() => op("Gemm", [x, weights, f([1, 2, 3])]), /broadcast/);
  assert.throws(() => op("MatMul", [f([], [20000, 0]), f([], [0, 20000])]), /Output exceeds/);
});

test("operator families cannot silently replace a registered kernel", () => {
  const first = () => [];
  const second = () => [];
  assert.equal(createKernelRegistry({ Add: first }, { Sub: second }).get("Add"), first);
  assert.throws(() => createKernelRegistry({ Add: first }, { Add: second }), /Duplicate operator kernel: Add/);
});
