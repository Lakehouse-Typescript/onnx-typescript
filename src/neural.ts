import { Tensor, elementCount } from "./tensor.js";
import { axisIndex, broadcastIndex, generate, outputSize, type Context, type Kernel } from "./ops/common.js";

const decoder = new TextDecoder();

// Convolution and pooling use the same spatial windows. N and C are kept outside
// the spatial offset so a window can be reused across groups, batches and channels.
function windows(ctx: Context, kernel: readonly number[]) {
  const input = ctx.input().dims.slice(2);
  const rank = input.length;
  const steps = ctx.list("strides") ?? input.map(() => 1);
  const dilation = ctx.list("dilations") ?? input.map(() => 1);
  const pads = ctx.list("pads") ?? input.map(() => 0).concat(input.map(() => 0));
  const auto = decoder.decode(ctx.attr("auto_pad")?.s) || "NOTSET";
  const ceil = ctx.int("ceil_mode", 0);
  if (!rank || [kernel, steps, dilation].some(list =>
    list.length !== rank || list.some(n => !Number.isSafeInteger(n) || n <= 0))) {
    throw new RangeError("Expected a positive kernel, stride and dilation per spatial axis.");
  }
  if (pads.length !== 2 * rank || pads.some(p => !Number.isSafeInteger(p) || p < 0)) {
    throw new RangeError("Invalid spatial padding.");
  }
  if (!["NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"].includes(auto) || (auto !== "NOTSET" && ctx.attr("pads"))) {
    throw new Error("Expected explicit pads or a valid auto_pad mode.");
  }
  const output = input.map((n, i) => {
    const extent = (kernel[i] - 1) * dilation[i] + 1;
    if (auto.startsWith("SAME")) {
      const length = Math.ceil(n / steps[i]);
      const total = Math.max(0, (length - 1) * steps[i] + extent - n);
      pads[i] = auto === "SAME_LOWER" ? Math.ceil(total / 2) : Math.floor(total / 2);
      pads[i + rank] = total - pads[i];
      return length;
    }
    const size = (n + pads[i] + pads[i + rank] - extent) / steps[i] + 1;
    let length = ceil ? Math.ceil(size) : Math.floor(size);
    if (ceil && (length - 1) * steps[i] >= n + pads[i]) --length;
    return length;
  });
  const kernelSize = outputSize(kernel);
  const plane = elementCount(input);
  const outPlane = elementCount(output);
  // Negative offsets represent padding, including partial windows in ceil mode.
  function index(out: number, k: number, columnMajor = false): number {
    let offset = 0, step = 1, padded = false;
    for (let d = rank - 1; d >= 0; --d) {
      const coord = (out % output[d]) * steps[d] - pads[d] + (k % kernel[d]) * dilation[d];
      if (coord < 0 || coord >= input[d]) padded = true;
      offset = columnMajor ? offset * input[d] + coord : offset + step * coord;
      step *= input[d];
      out = Math.floor(out / output[d]);
      k = Math.floor(k / kernel[d]);
    }
    return padded ? -1 : offset;
  }
  return { output, kernelSize, plane, outPlane, index };
}

function conv(ctx: Context) {
  const [x, w, bias] = ctx.matching();
  const group = ctx.int("group", 1);
  const [batch, channels] = x.dims, [filters, perGroup, ...kernel] = w.dims;
  const declared = ctx.list("kernel_shape");
  if (declared && declared.join() !== kernel.join()) throw new Error("kernel_shape must match the convolution weights.");
  if (group < 1 || channels !== group * perGroup || filters % group) throw new Error("Incompatible channel groups.");
  if (bias && (bias.dims.length !== 1 || bias.size !== filters)) throw new Error("Expected one bias per filter.");
  const { output, kernelSize, plane, outPlane, index } = windows(ctx, kernel);
  return generate(x.type, [batch, filters, ...output], i => {
    const col = i % outPlane;
    const f = Math.floor(i / outPlane) % filters;
    const b = Math.floor(i / (outPlane * filters));
    const groupStart = Math.floor(f / (filters / group)) * perGroup;
    const inputBase = (b * channels + groupStart) * plane;
    let sum = bias ? Number(bias.data[f]) : 0;
    for (let k = 0; k < kernelSize; ++k) {
      const offset = index(col, k);
      if (offset < 0) continue;
      for (let c = 0; c < perGroup; ++c) {
        sum += Number(x.data[inputBase + c * plane + offset]) * Number(w.data[(f * perGroup + c) * kernelSize + k]);
      }
    }
    return sum;
  });
}

function pool(ctx: Context) {
  const x = ctx.input();
  const global = ctx.op.startsWith("Global");
  const max = ctx.op.endsWith("MaxPool");
  const lp = ctx.op.endsWith("LpPool");
  const power = ctx.int("p", 2);
  if (lp && power <= 0) throw new Error("Expected positive p for LpPool.");
  const includePad = ctx.int("count_include_pad", 0);
  const columnMajor = Boolean(ctx.int("storage_order", 0));
  const kernel = global ? x.dims.slice(2) : ctx.list("kernel_shape")!;
  const { output, kernelSize, plane, outPlane, index } = windows(ctx, kernel);
  const dims = [...x.dims.slice(0, 2), ...output];
  const indices = ctx.node.output[1] ? new BigInt64Array(outputSize(dims)) : undefined;
  const result = generate(x.type, dims, i => {
    const base = Math.floor(i / outPlane) * plane;
    let value = max ? -Infinity : 0, count = 0;
    for (let k = 0; k < kernelSize; ++k) {
      const offset = index(i % outPlane, k);
      if (offset < 0) {
        if (includePad) ++count;
        continue;
      }
      const current = Number(x.data[base + offset]);
      if (!max) value += lp ? Math.abs(current) ** power : current;
      else if (count === 0 || current > value) {
        value = current;
        if (indices) indices[i] = BigInt(base + (columnMajor ? index(i % outPlane, k, true) : offset));
      }
      ++count;
    }
    return max ? value : lp ? value ** (1 / power) : value / count;
  });
  return indices ? [result, new Tensor("int64", indices, dims)] : result;
}

function batchNorm(ctx: Context) {
  const x = ctx.input();
  const channels = x.dims[1] ?? 1;
  const plane = elementCount(x.dims.slice(2));
  const params = [1, 2, 3, 4].map(i => ctx.input(i));
  if (ctx.int("training_mode", 0) || ctx.node.output.slice(1).some(Boolean) || !ctx.int("spatial", 1)) {
    throw new Error("BatchNormalization requires inference mode and spatial statistics.");
  }
  if (params.some(t => t.dims.length !== 1 || t.size !== channels)) throw new Error("Expected one statistic per channel.");
  const [scale, bias, mean, variance] = params;
  const epsilon = ctx.float("epsilon", 1e-5);
  return generate(x.type, x.dims, i => {
    const c = Math.floor(i / plane) % channels;
    return (Number(x.data[i]) - Number(mean.data[c])) * Number(scale.data[c])
      / Math.sqrt(Number(variance.data[c]) + epsilon) + Number(bias.data[c]);
  });
}

function normalize(ctx: Context) {
  const x = ctx.input(), scale = ctx.input(1), bias = ctx.inputs[2];
  const instance = ctx.op === "InstanceNormalization";
  const axis = instance ? 2 : axisIndex(ctx.int("axis", -1), x.dims.length);
  if (instance && (x.dims.length < 3 || [scale, bias!].some(t => t.dims.length !== 1 || t.size !== x.dims[1]))) {
    throw new Error("Expected an NCHW tensor and one scale and bias per channel.");
  }
  if (ctx.int("stash_type", 1) !== 1) throw new Error("LayerNormalization requires float32 statistics.");
  const epsilon = ctx.float("epsilon", 1e-5);
  const shape = x.dims.map((d, i) => i < axis ? d : 1);
  const stride = elementCount(x.dims.slice(axis));
  const groups = outputSize(shape);
  const mean = new Float32Array(groups), inv = new Float32Array(groups);
  for (let g = 0; g < groups; ++g) {
    let sum = 0, sq = 0;
    for (let j = 0; j < stride; ++j) sum += Number(x.data[g * stride + j]);
    mean[g] = sum / stride;
    for (let j = 0; j < stride; ++j) sq += (Number(x.data[g * stride + j]) - mean[g]) ** 2;
    inv[g] = 1 / Math.sqrt(sq / stride + epsilon);
  }
  const channel = (i: number) => Math.floor(i / stride) % x.dims[1];
  const s = instance ? channel : broadcastIndex(scale.dims, x.dims);
  const b = instance ? channel : bias && broadcastIndex(bias.dims, x.dims);
  const y = generate(x.type, x.dims, i => {
    const g = Math.floor(i / stride);
    return (Number(x.data[i]) - mean[g]) * inv[g] * Number(scale.data[s(i)]) + (bias ? Number(bias.data[b!(i)]) : 0);
  });
  return ctx.node.output.length > 1 ? [y, new Tensor("float32", mean, shape), new Tensor("float32", inv, shape)] : y;
}

function localResponse(ctx: Context) {
  const x = ctx.input();
  const size = ctx.int("size");
  if (x.dims.length < 2 || !Number.isSafeInteger(size) || size < 1) {
    throw new Error("LRN requires a channel axis and a positive window size.");
  }
  const channels = x.dims[1];
  const inner = elementCount(x.dims.slice(2));
  const bias = ctx.float("bias", 1), alpha = ctx.float("alpha", 1e-4), beta = ctx.float("beta", 0.75);
  const left = Math.floor((size - 1) / 2), right = Math.ceil((size - 1) / 2);
  return generate(x.type, x.dims, i => {
    const c = Math.floor(i / inner) % channels;
    let sum = 0;
    const last = Math.min(channels - 1, c + right);
    for (let j = Math.max(0, c - left); j <= last; ++j) sum += Number(x.data[i + (j - c) * inner]) ** 2;
    return Number(x.data[i]) / (bias + alpha * sum / size) ** beta;
  });
}

function dropout(ctx: Context) {
  if (ctx.inputs[2]?.data[0]) throw new Error("Dropout requires inference mode.");
  const x = ctx.input();
  return ctx.node.output[1] ? [x, generate("bool", x.dims, () => 1)] : x;
}

export const neural: Record<string, Kernel> = {
  Conv: conv, MaxPool: pool, AveragePool: pool, LpPool: pool,
  GlobalMaxPool: pool, GlobalAveragePool: pool, GlobalLpPool: pool,
  LRN: localResponse, BatchNormalization: batchNorm, InstanceNormalization: normalize, LayerNormalization: normalize, Dropout: dropout,
};
