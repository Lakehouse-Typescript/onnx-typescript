import { type Tensor } from "../tensor.js";
import { type Context, type Kernel, broadcast, broadcastIndex, generate, isBig } from "./common.js";

function multiply(ctx: Context): Tensor {
  const [a, b, bias] = ctx.matching();
  const gemm = ctx.op === "Gemm";
  if (!a.dims.length || !b?.dims.length) throw new Error(`${ctx.op} expects two inputs of rank at least one`);
  if (gemm && (b.dims.length !== 2 || (ctx.opset < 29 && a.dims.length !== 2))) {
    throw new Error(`Gemm expects rank-2 matrices at opset ${ctx.opset}, received [${a.dims}] and [${b.dims}]`);
  }
  const transA = gemm && a.dims.length > 1 && ctx.int("transA", 0) !== 0;
  const transB = gemm && ctx.int("transB", 0) !== 0;
  // A vector on the left is one row. A vector on the right is one column.
  const left = a.dims.length === 1 ? [1, ...a.dims] : a.dims;
  const right = b.dims.length === 1 ? [...b.dims, 1] : b.dims;
  const m = left.at(transA ? -1 : -2)!;
  const k = left.at(transA ? -2 : -1)!;
  const n = right.at(transB ? -2 : -1)!;
  if (k !== right.at(transB ? -1 : -2)) {
    throw new Error(`${ctx.op} inner dimensions differ for [${a.dims}] and [${b.dims}]`);
  }
  const aBatch = left.slice(0, -2), bBatch = right.slice(0, -2);
  const batch = broadcast([aBatch, bBatch]);
  const aMatrix = broadcastIndex(aBatch, batch), bMatrix = broadcastIndex(bBatch, batch);
  const dims = [...batch];
  if (a.dims.length > 1) dims.push(m);
  if (b.dims.length > 1) dims.push(n);
  const biasIndex = bias && broadcastIndex(bias.dims, dims);
  const alpha = ctx.float("alpha", 1), beta = ctx.float("beta", 1);
  const aStride = transA ? m : 1, bStride = transB ? 1 : n;
  const wide = isBig(a.type);
  const integral = !a.type.includes("float");
  return generate(a.type, dims, i => {
    const group = Math.floor(i / (m * n));
    const row = Math.floor(i / n) % m, col = i % n;
    let ai = aMatrix(group) * m * k + (transA ? row : row * k);
    let bi = bMatrix(group) * k * n + (transB ? col * k : col);
    const c = bias && beta !== 0 ? bias.data[biasIndex(i)] : 0;
    if (wide) {
      let total = 0n;
      for (let j = 0; j < k; j++, ai += aStride, bi += bStride) {
        total += (a.data[ai] as bigint) * (b.data[bi] as bigint);
      }
      if (Number.isInteger(alpha) && Number.isInteger(beta)) return total * BigInt(alpha) + BigInt(c) * BigInt(beta);
      return Number(total) * alpha + Number(c) * beta;
    }
    let total = 0;
    for (let j = 0; j < k; j++, ai += aStride, bi += bStride) {
      const x = a.data[ai] as number, y = b.data[bi] as number;
      total += integral ? Math.imul(x, y) : x * y;
    }
    return alpha * total + beta * Number(c);
  });
}

export const linalg: Record<string, Kernel> = { MatMul: multiply, Gemm: multiply };
