import { Tensor, elementCount, tensorFromProto } from "../tensor.js";
import {
  type Context, type Kernel, axesOf, axisIndex, broadcast, broadcastIndex,
  generate, offset, outputSize, strides, vector,
} from "./common.js";

function reshape(ctx: Context): Tensor {
  const x = ctx.input();
  const dims = ctx.opset < 5 ? ctx.list("shape") : vector(ctx.input(1));
  if (!dims) throw new Error("Reshape requires a shape");
  const allowZero = ctx.int("allowzero", 0);
  let infer = -1;
  for (const [i, n] of dims.entries()) {
    if (n === -1) {
      if (infer !== -1) throw new Error("Reshape can infer at most one dimension");
      infer = i;
      dims[i] = 1;
    } else if (n === 0 && !allowZero) {
      if (i >= x.dims.length) throw new Error(`Reshape cannot copy dimension ${i}`);
      dims[i] = x.dims[i];
    }
  }
  const count = elementCount(dims);
  if (infer !== -1) {
    if (!count || x.size % count) throw new Error("Reshape cannot infer an integral dimension");
    dims[infer] = x.size / count;
  } else if (count !== x.size) throw new Error(`Reshape changes the element count from ${x.size} to ${count}`);
  outputSize(dims);
  return new Tensor(x.type, x.data, dims);
}

function reshapeAxes(ctx: Context): Tensor {
  const x = ctx.input();
  const rank = x.dims.length;
  let dims: number[];
  if (ctx.op === "Flatten") {
    const axis = axisIndex(ctx.int("axis", 1), rank, true);
    dims = [elementCount(x.dims.slice(0, axis)), elementCount(x.dims.slice(axis))];
  } else {
    const axesTensor = ctx.inputs[1];
    const raw = ctx.op === "Unsqueeze" && axesTensor?.type === "int64" && axesTensor.dims.length === 0
      ? [Number(axesTensor.data[0])] : axesTensor ? vector(axesTensor) : ctx.list("axes");
    if (ctx.op === "Squeeze") {
      const axes = raw ? axesOf(raw, rank) : x.dims.flatMap((n, i) => n === 1 ? [i] : []);
      if (axes.some(a => x.dims[a] !== 1)) throw new Error("Squeeze can only remove dimensions of length one");
      dims = x.dims.filter((_, i) => !axes.includes(i));
    } else {
      if (!raw) throw new Error("Unsqueeze requires axes");
      const axes = new Set(axesOf(raw, rank + raw.length));
      let source = 0;
      dims = Array.from({ length: rank + raw.length }, (_, i) => axes.has(i) ? 1 : x.dims[source++]);
    }
  }
  outputSize(dims);
  return new Tensor(x.type, x.data, dims);
}

function transpose(ctx: Context): Tensor {
  const x = ctx.input();
  const rank = x.dims.length;
  const perm = ctx.list("perm") ?? x.dims.map((_, i) => rank - i - 1);
  if (perm.length !== rank || new Set(perm).size !== rank || perm.some(a => a < 0 || a >= rank)) {
    throw new Error(`Transpose requires a permutation of ${rank} axes`);
  }
  const dims = perm.map(a => x.dims[a]);
  const source = strides(x.dims);
  const steps = perm.map(a => source[a]);
  return generate(x.type, dims, i => x.data[offset(i, dims, steps)]);
}

function shape(ctx: Context): Tensor {
  const dims = ctx.input().dims;
  const result = dims.slice(ctx.int("start", 0), ctx.int("end", dims.length));
  return new Tensor("int64", result, [result.length]);
}

function constantOfShape(ctx: Context): Tensor {
  const dims = vector(ctx.input());
  const value = ctx.attr("value")?.t;
  const tensor = value && tensorFromProto(value);
  if (tensor && tensor.size !== 1) throw new Error("ConstantOfShape requires a single fill value");
  return generate(tensor?.type ?? "float32", dims, () => tensor?.data[0] ?? 0);
}

function range(ctx: Context): Tensor {
  const args = ctx.matching();
  // ONNX function expansions such as AffineGrid pass single-element vectors.
  if (args.length !== 3 || args.some(x => x.size !== 1)) throw new Error("Range expects three single-element inputs");
  const [start, limit, delta] = args.map(x => x.data[0]);
  const type = args[0].type;
  if (delta === 0 || delta === 0n) throw new Error("Range requires a nonzero delta");
  if (typeof start === "bigint" && typeof limit === "bigint" && typeof delta === "bigint") {
    const length = delta < 0n ? start - limit : limit - start;
    const step = delta < 0n ? -delta : delta;
    const count = length <= 0n ? 0 : Number((length + step - 1n) / step);
    return generate(type, [count], i => start + BigInt(i) * delta);
  }
  const count = Math.max(0, Math.ceil((Number(limit) - Number(start)) / Number(delta)));
  const half = type === "float16" || type === "bfloat16";
  const stash = ctx.int("stash_type", 1);
  if (half && stash !== 1 && stash !== 11) throw new Error("Range requires float32 or float64 accumulation for half inputs");
  return generate(type, [count], i => {
    const value = Number(start) + i * Number(delta);
    return half && stash === 1 ? Math.fround(value) : value;
  });
}

function expand(ctx: Context): Tensor {
  const x = ctx.input();
  const shape = vector(ctx.input(1));
  const dims = broadcast([x.dims, shape]);
  const index = broadcastIndex(x.dims, dims);
  return generate(x.type, dims, i => x.data[index(i)]);
}

function tile(ctx: Context): Tensor {
  const x = ctx.input(), repeats = vector(ctx.input(1));
  if (repeats.length !== x.dims.length || repeats.some(n => !Number.isSafeInteger(n) || n < 0)) {
    throw new Error("Tile requires a nonnegative repeat count per dimension");
  }
  const dims = x.dims.map((n, i) => n * repeats[i]);
  const steps = strides(x.dims);
  return generate(x.type, dims, i => {
    let from = 0;
    for (let a = dims.length - 1; a >= 0; a--) {
      from += (i % x.dims[a]) * steps[a];
      i = Math.floor(i / dims[a]);
    }
    return x.data[from];
  });
}

function gather(ctx: Context): Tensor {
  const x = ctx.input(), indices = ctx.input(1);
  if (indices.type !== "int32" && indices.type !== "int64") throw new Error(`${ctx.op} requires integer indices`);
  const axis = axisIndex(ctx.int("axis", 0), x.dims.length);
  const width = x.dims[axis];
  const read = (i: number) => {
    const k = Number(indices.data[i]);
    if (k < -width || k >= width) throw new Error(`${ctx.op} index ${k} out of range for axis ${axis} of length ${width}`);
    return k < 0 ? k + width : k;
  };
  const tail = x.dims.slice(axis + 1);
  const inner = elementCount(tail);
  if (ctx.op === "GatherElements") {
    if (indices.dims.length !== x.dims.length || indices.dims.some((d, i) => i !== axis && d > x.dims[i])) {
      throw new Error("GatherElements indices must fit the data dimensions outside the gather axis");
    }
    const steps = strides(x.dims);
    steps[axis] = 0;
    return generate(x.type, indices.dims, i => x.data[offset(i, indices.dims, steps) + read(i) * inner]);
  }
  const dims = [...x.dims.slice(0, axis), ...indices.dims, ...tail];
  return generate(x.type, dims, i => {
    const block = Math.floor(i / inner);
    const source = Math.floor(block / indices.size) * width + read(block % indices.size);
    return x.data[source * inner + i % inner];
  });
}

function concat(ctx: Context): Tensor {
  const xs = ctx.matching();
  const dims = [...xs[0].dims];
  const axis = axisIndex(ctx.int("axis", 1), dims.length);
  const inner = elementCount(dims.slice(axis + 1));
  dims[axis] = 0;
  const lengths = xs.map(x => {
    if (x.dims.length !== dims.length || x.dims.some((n, a) => a !== axis && n !== dims[a])) {
      throw new Error("Concat dimensions differ outside the concat axis");
    }
    dims[axis] += x.dims[axis];
    return x.dims[axis] * inner;
  });
  let source = 0, start = 0;
  const row = dims[axis] * inner;
  return generate(xs[0].type, dims, i => {
    const column = i % row;
    if (column === 0) source = start = 0;
    while (column >= start + lengths[source]) start += lengths[source++];
    return xs[source].data[Math.floor(i / row) * lengths[source] + column - start];
  });
}

function split(ctx: Context): Tensor[] {
  const x = ctx.input();
  const axis = axisIndex(ctx.int("axis", 0), x.dims.length);
  const width = x.dims[axis];
  const count = ctx.node.output.length;
  let sizes = ctx.inputs[1] ? vector(ctx.inputs[1]) : ctx.list("split");
  if (!count) throw new Error("Split requires at least one output");
  if (ctx.opset >= 18 && (sizes !== undefined) === (ctx.attr("num_outputs") !== undefined)) {
    throw new Error("Split requires exactly one of split and num_outputs");
  }
  if (!sizes) {
    if (ctx.int("num_outputs", count) !== count || (ctx.opset < 18 && width % count)) {
      throw new Error("Split output count is incompatible with the input");
    }
    const chunk = Math.ceil(width / count);
    sizes = new Array<number>(count).fill(chunk);
    sizes[count - 1] = width - chunk * (count - 1);
  }
  if (sizes.length !== count || sizes.some(n => n < 0) || sizes.reduce((a, b) => a + b, 0) !== width) {
    throw new Error(`Split sizes must cover the entire axis of length ${width}`);
  }
  const inner = elementCount(x.dims.slice(axis + 1));
  let start = 0;
  return sizes.map(size => {
    const dims = [...x.dims];
    dims[axis] = size;
    const block = inner * size;
    const result = generate(x.type, dims, i => x.data[Math.floor(i / block) * width * inner + start + i % block]);
    start += block;
    return result;
  });
}

function slice(ctx: Context): Tensor {
  const x = ctx.input();
  const dims = [...x.dims];
  const read = (idx: number, key: string) => ctx.inputs[idx] ? vector(ctx.inputs[idx], true) : ctx.list(key);
  const starts = read(1, "starts"), ends = read(2, "ends");
  if (!starts || !ends) throw new Error("Slice requires starts and ends");
  const axes = axesOf(read(3, "axes") ?? starts.map((_, i) => i), dims.length);
  const steps = read(4, "steps") ?? starts.map(() => 1);
  if ([starts, ends, steps].some(v => v.length !== axes.length) || steps.includes(0)) {
    throw new Error("Slice requires equally sized parameter vectors and nonzero steps");
  }
  let origin = 0;
  const source = strides(dims);
  for (const [i, a] of axes.entries()) {
    const n = dims[a], step = steps[i];
    if (n === 0) continue;
    const clamp = (v: number, min: number) => Math.max(min, Math.min(v < 0 ? v + n : v, step > 0 ? n : n - 1));
    const start = clamp(starts[i], 0), end = clamp(ends[i], step > 0 ? 0 : -1);
    dims[a] = Math.max(0, Math.ceil((end - start) / step));
    origin += start * source[a];
    source[a] *= step;
  }
  return generate(x.type, dims, i => x.data[origin + offset(i, dims, source)]);
}

export const layout: Record<string, Kernel> = {
  Reshape: reshape, Squeeze: reshapeAxes, Unsqueeze: reshapeAxes, Flatten: reshapeAxes,
  Transpose: transpose, Shape: shape, Size: ctx => new Tensor("int64", [ctx.input().size], []),
  Range: range, ConstantOfShape: constantOfShape, Expand: expand, Tile: tile, Gather: gather, GatherElements: gather,
  Concat: concat, Split: split, Slice: slice,
};
