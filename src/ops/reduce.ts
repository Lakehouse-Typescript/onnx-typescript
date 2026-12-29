import { Tensor, roundHalf, elementCount, type DataType } from "../tensor.js";
import {
  type Context, type Kernel, axesOf, axisIndex, generate, isBig,
  offset, outputSize, strides, vector,
} from "./common.js";

function softmax(ctx: Context): Tensor {
  const x = ctx.input();
  const half = ctx.op === "Softmax" && (x.type === "float16" || x.type === "bfloat16") ? x.type : undefined;
  const legacy = ctx.opset < 13;
  const axis = axisIndex(ctx.int("axis", legacy ? 1 : -1), x.dims.length);
  // Opsets before 13 coerce the complete suffix into one dimension.
  const width = legacy ? elementCount(x.dims.slice(axis)) : x.dims[axis];
  const inner = legacy ? 1 : elementCount(x.dims.slice(axis + 1));
  const out = new Float64Array(outputSize(x.dims));
  for (let base = 0; base < x.size; base += width * inner) {
    for (let lane = 0; lane < inner; lane++) {
      const start = base + lane;
      let max = -Infinity, peak = start, tail = 0;
      for (let j = 0; j < width; j++) {
        const k = start + j * inner;
        const value = Number(x.data[k]);
        if (value > max) { max = value; peak = k; }
      }
      if (ctx.op === "Hardmax") {
        out[peak] = 1;
        continue;
      }
      // Match the reference tensor operations at half precision. The exponential
      // and reduction are rounded before division, including the shifted input.
      if (half) {
        let sum = 0;
        for (let j = 0; j < width; j++) {
          const k = start + j * inner;
          const shifted = roundHalf(Number(x.data[k]) - max, half);
          out[k] = roundHalf(Math.exp(shifted), half);
          sum += out[k];
          if (half === "bfloat16") sum = roundHalf(sum, half);
        }
        const divisor = roundHalf(sum, half);
        for (let j = 0; j < width; j++) out[start + j * inner] /= divisor;
        continue;
      }
      for (let j = 0; j < width; j++) {
        const k = start + j * inner;
        const shifted = Number(x.data[k]) - max;
        const exp = Math.exp(shifted);
        if (k !== peak) tail += exp;
        out[k] = ctx.op === "Softmax" ? exp : shifted;
      }
      // Preserve tiny log probabilities when the peak dominates the sum.
      const log = Math.log1p(tail);
      for (let j = 0; j < width; j++) {
        const k = start + j * inner;
        out[k] = ctx.op === "Softmax" ? out[k] / (1 + tail) : out[k] - log;
      }
    }
  }
  return new Tensor(x.type, out, x.dims);
}

function argExtreme(ctx: Context): Tensor {
  const x = ctx.input();
  const axis = axisIndex(ctx.int("axis", 0), x.dims.length);
  const width = x.dims[axis], inner = elementCount(x.dims.slice(axis + 1));
  if (!width) throw new Error(`${ctx.op} cannot select from an empty axis`);
  const last = ctx.int("select_last_index", 0), dims = [...x.dims];
  if (ctx.int("keepdims", 1)) dims[axis] = 1;
  else dims.splice(axis, 1);
  return generate("int64", dims, i => {
    const start = Math.floor(i / inner) * width * inner + i % inner;
    let best = x.data[start], index = 0;
    for (let j = 1; j < width; j++) {
      const v = x.data[start + j * inner];
      if ((ctx.op === "ArgMax" ? v > best : v < best) || (last && v === best)) {
        best = v;
        index = j;
      }
    }
    return index;
  });
}

function identity(op: string, type: DataType): number | bigint {
  if (op === "ReduceProd") return isBig(type) ? 1n : 1;
  if (op !== "ReduceMax" && op !== "ReduceMin") return isBig(type) ? 0n : 0;
  const low = op === "ReduceMax";
  if (type.includes("float")) return low ? -Infinity : Infinity;
  if (type === "bool") return low ? 0 : 1;
  const signed = type.startsWith("int");
  const bits = Number(type.replace(/^u?int/, "")) - Number(signed);
  const boundary = 1n << BigInt(bits);
  const value = low ? (signed ? -boundary : 0n) : boundary - 1n;
  return isBig(type) ? value : Number(value);
}

function reduce(ctx: Context): Tensor {
  const x = ctx.input();
  const raw = ctx.inputs[1] ? vector(ctx.inputs[1]) : ctx.list("axes");
  const axes = raw?.length || ctx.int("noop_with_empty_axes", 0)
    ? axesOf(raw ?? [], x.dims.length) : x.dims.map((_, i) => i);
  const keep = ctx.int("keepdims", 1);
  const dims = x.dims.flatMap((n, i) => axes.includes(i) ? (keep ? [1] : []) : [n]);
  const steps = strides(x.dims);
  const outer = steps.filter((_, i) => !axes.includes(i) || keep);
  const inner = axes.map(a => steps[a]);
  const reduced = axes.map(a => x.dims[a]);
  const count = elementCount(reduced);
  const op = ctx.op;
  const init = identity(op, x.type);
  const wide = isBig(x.type) && op !== "ReduceLogSumExp" && op !== "ReduceLogSum" && op !== "ReduceL2";
  return generate(x.type, dims, i => {
    const start = offset(i, dims, outer);
    const at = (j: number) => x.data[start + offset(j, reduced, inner)];
    if (wide) {
      let total = init as bigint;
      for (let j = 0; j < count; j++) {
        const v = at(j) as bigint;
        switch (op) {
          case "ReduceMax": if (v > total) total = v; break;
          case "ReduceMin": if (v < total) total = v; break;
          case "ReduceProd": total = BigInt.asUintN(64, total * v); break;
          case "ReduceL1": total += v < 0n ? -v : v; break;
          case "ReduceSumSquare": total += v * v; break;
          default: total += v;
        }
      }
      return op === "ReduceMean" ? total / BigInt(count) : total;
    }
    let total = Number(init);
    if (op === "ReduceLogSumExp") {
      let max = -Infinity, peak = 0;
      for (let j = 0; j < count; j++) {
        const v = Number(at(j));
        if (Number.isNaN(v)) return v;
        if (v > max) { max = v; peak = j; }
      }
      if (!Number.isFinite(max)) return max;
      for (let j = 0; j < count; j++) if (j !== peak) total += Math.exp(Number(at(j)) - max);
      return Math.log1p(total) + max;
    }
    for (let j = 0; j < count; j++) {
      const v = Number(at(j));
      switch (op) {
        case "ReduceMax": total = Math.max(total, v); break;
        case "ReduceMin": total = Math.min(total, v); break;
        case "ReduceProd": total = x.type.includes("float") ? total * v : Math.imul(total, v); break;
        case "ReduceL1": total += Math.abs(v); break;
        case "ReduceL2":
        case "ReduceSumSquare": total += v * v; break;
        default: total += v;
      }
    }
    switch (op) {
      case "ReduceMean": return total / count;
      case "ReduceL2": return Math.sqrt(total);
      case "ReduceLogSum": return Math.log(total);
      default: return total;
    }
  });
}

export const reductions: Record<string, Kernel> = {
  Softmax: softmax, Hardmax: softmax, LogSoftmax: softmax, ArgMax: argExtreme, ArgMin: argExtreme,
  ReduceSum: reduce, ReduceMean: reduce, ReduceProd: reduce, ReduceMax: reduce, ReduceMin: reduce,
  ReduceL1: reduce, ReduceL2: reduce, ReduceLogSum: reduce, ReduceLogSumExp: reduce, ReduceSumSquare: reduce,
};
