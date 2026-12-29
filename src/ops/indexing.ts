import { Tensor, elementCount } from "../tensor.js";
import { type Context, type Kernel, axesOf, axisIndex, generate, outputSize, strides, vector } from "./common.js";

function topK(ctx: Context): Tensor[] {
  const x = ctx.input();
  const axis = axisIndex(ctx.int("axis", -1), x.dims.length);
  const width = x.dims[axis], inner = elementCount(x.dims.slice(axis + 1));
  const k = ctx.opset >= 10 ? vector(ctx.input(1)) : [ctx.int("k")];
  const count = k[0];
  if (k.length !== 1 || count <= 0 || count > width) throw new Error(`TopK expects one K in the range [1, ${width}]`);
  const largest = Boolean(ctx.int("largest", 1));
  const dims = [...x.dims];
  dims[axis] = count;
  const indices = new BigInt64Array(outputSize(dims));
  if (indices.length) {
    const order = new Uint32Array(outputSize([width]));
    for (let start = 0; start < x.size; start += width * inner) {
      for (let lane = 0; lane < inner; lane++) {
        for (let j = 0; j < width; j++) order[j] = j;
        order.sort((a, b) => {
          const left = x.data[start + lane + a * inner], right = x.data[start + lane + b * inner];
          if (left === right) return a - b;
          return (left > right) === largest ? -1 : 1;
        });
        const base = (start / width) * count + lane;
        for (let j = 0; j < count; j++) indices[base + j * inner] = BigInt(order[j]);
      }
    }
  }
  const values = generate(x.type, dims, i => {
    const start = Math.floor(i / (count * inner)) * width * inner;
    return x.data[start + Number(indices[i]) * inner + i % inner];
  });
  return [values, new Tensor("int64", indices, dims)];
}

function oneHot(ctx: Context): Tensor {
  const indices = ctx.input(), depth = ctx.input(1), values = ctx.input(2);
  if (depth.size !== 1 || depth.dims.length > 1 || values.size !== 2 || values.dims.length !== 1) {
    throw new Error("OneHot requires one depth and [off, on] values");
  }
  const n = Math.trunc(Number(depth.data[0]));
  const axis = axisIndex(ctx.int("axis", -1), indices.dims.length + 1);
  const dims = [...indices.dims];
  dims.splice(axis, 0, n);
  const inner = elementCount(indices.dims.slice(axis));
  return generate(values.type, dims, i => {
    const row = Math.floor(i / inner);
    const raw = Math.trunc(Number(indices.data[Math.floor(row / n) * inner + i % inner]));
    const index = raw < 0 && ctx.opset >= 11 ? raw + n : raw;
    return values.data[Number(index === row % n)];
  });
}

function trilu(ctx: Context): Tensor {
  const x = ctx.input(), k = ctx.inputs[1];
  if (x.dims.length < 2 || (k && (k.dims.length !== 0 || k.type !== "int64"))) {
    throw new Error("Trilu requires a matrix or batch of matrices and an optional int64 scalar");
  }
  const rows = x.dims.at(-2)!, cols = x.dims.at(-1)!;
  const diagonal = Number(k?.data[0] ?? 0), upper = ctx.int("upper", 1);
  return generate(x.type, x.dims, i => {
    const delta = i % cols - Math.floor(i / cols) % rows;
    return (upper ? delta >= diagonal : delta <= diagonal) ? x.data[i] : 0;
  });
}

function gatherND(ctx: Context): Tensor {
  const x = ctx.input(), indices = ctx.input(1);
  const batch = ctx.int("batch_dims", 0);
  const k = indices.dims.at(-1)!;
  const validIndices = indices.type === "int64" || (ctx.opset >= 29 && indices.type === "int32");
  if (!validIndices || batch < 0 || batch >= Math.min(x.dims.length, indices.dims.length)
    || k < 1 || k > x.dims.length - batch || indices.dims.slice(0, batch).some((n, a) => n !== x.dims[a])) {
    throw new Error("GatherND requires matching batch dimensions and valid index tuples");
  }
  const tail = x.dims.slice(batch + k);
  const dims = [...indices.dims.slice(0, -1), ...tail];
  const block = elementCount(tail);
  const perBatch = elementCount(indices.dims.slice(batch, -1));
  const batchSize = elementCount(x.dims.slice(batch));
  const steps = strides(x.dims);
  let source = 0;
  return generate(x.type, dims, i => {
    if (i % block === 0) {
      const tuple = Math.floor(i / block);
      source = Math.floor(tuple / perBatch) * batchSize;
      for (let j = 0; j < k; j++) {
        const index = Number(indices.data[tuple * k + j]);
        const width = x.dims[batch + j];
        if (index < -width || index >= width) throw new Error(`GatherND index ${index} out of bounds`);
        source += (index < 0 ? index + width : index) * steps[batch + j];
      }
    }
    return x.data[source + i % block];
  });
}

function pad(ctx: Context): Tensor {
  const x = ctx.input(), fill = ctx.inputs[2];
  const rank = x.dims.length;
  const pads = ctx.opset >= 11 ? vector(ctx.input(1)) : ctx.list("pads");
  const axes = ctx.inputs[3] ? axesOf(vector(ctx.inputs[3], true), rank) : x.dims.map((_, i) => i);
  if (!pads || pads.length !== 2 * axes.length || pads.some(n => !Number.isSafeInteger(n))) {
    throw new Error("Pad expects a beginning and ending pad per axis");
  }
  if (fill && (fill.size !== 1 || fill.type !== x.type)) throw new Error("Pad requires one matching fill value");
  const mode = new TextDecoder().decode(ctx.attr("mode")?.s) || "constant";
  if (!["constant", "reflect", "edge", "wrap"].includes(mode)) throw new Error(`Unknown Pad mode ${mode}`);
  const value = fill?.data[0] ?? (x.type === "string" ? "" : ctx.float("value", 0));
  const before = new Array<number>(rank).fill(0), dims = [...x.dims], cropped = [...x.dims];
  const steps = strides(x.dims);
  let origin = 0;
  axes.forEach((a, i) => {
    const left = pads[i], right = pads[axes.length + i];
    before[a] = Math.max(0, left);
    dims[a] += left + right;
    // Negative pads crop first, so wrapping starts at the first retained element.
    origin += Math.max(0, -left) * steps[a];
    cropped[a] += Math.min(0, left) + Math.min(0, right);
    if (mode === "reflect" && Math.max(left, right) > 0 && Math.max(left, right) >= cropped[a]) {
      throw new Error("Reflect padding must be smaller than the cropped dimension");
    }
    if (mode !== "constant" && cropped[a] < 0) throw new Error("Pad removed more elements than the axis contains");
  });
  return generate(x.type, dims, i => {
    let from = origin;
    for (let a = rank - 1; a >= 0; a--) {
      const n = cropped[a];
      let coord = i % dims[a] - before[a];
      i = Math.floor(i / dims[a]);
      if (coord < 0 || coord >= n) {
        if (mode === "constant") return value;
        if (!n) throw new Error(`Cannot use ${mode} padding on an empty axis`);
        if (mode === "edge" || n === 1) coord = Math.max(0, Math.min(n - 1, coord));
        else {
          const period = mode === "reflect" ? 2 * (n - 1) : n;
          coord = ((coord % period) + period) % period;
          if (coord >= n) coord = period - coord;
        }
      }
      from += coord * steps[a];
    }
    return x.data[from];
  });
}

export const indexing: Record<string, Kernel> = {
  TopK: topK, OneHot: oneHot, Trilu: trilu, GatherND: gatherND, Pad: pad,
};
