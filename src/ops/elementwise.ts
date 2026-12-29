import { dataType, type DataType, type Tensor } from "../tensor.js";
import { type Context, type Kernel, type Scalar, broadcast, broadcastIndex, generate, isBig } from "./common.js";

function unary(fn: (x: number) => number, type?: DataType): Kernel {
  return ctx => {
    const x = ctx.input();
    return generate(type ?? x.type, x.dims, i => fn(Number(x.data[i])));
  };
}

function activation(fn: (x: number, alpha: number, beta: number) => number, alpha: number, beta = 0): Kernel {
  return ctx => {
    const a = ctx.float("alpha", alpha);
    const b = ctx.float(ctx.op === "Selu" ? "gamma" : "beta", beta);
    return unary(x => fn(x, a, b))(ctx);
  };
}

// Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7.
function erf(x: number): number {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return Math.sign(x) * (1 - p * Math.exp(-x * x));
}

function gelu(ctx: Context) {
  const method = new TextDecoder().decode(ctx.attr("approximate")?.s) || "none";
  if (method !== "tanh" && method !== "none") throw new Error(`Unsupported Gelu approximation ${method}`);
  const cdf = method === "tanh"
    ? (x: number) => Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))
    : (x: number) => erf(x / Math.SQRT2);
  return unary(x => 0.5 * x * (1 + cdf(x)))(ctx);
}

function roundEven(x: number): number {
  const low = Math.floor(x);
  return x - low === 0.5 && low % 2 === 0 ? low : Math.round(x);
}

function softplus(x: number): number {
  return Math.max(0, x) + Math.log1p(Math.exp(-Math.abs(x)));
}

function cast(ctx: Context): Tensor {
  const x = ctx.input();
  const to = ctx.op === "Cast" ? dataType(ctx.int("to")) : ctx.input(1).type;
  if (to === x.type) return x;
  return generate(to, x.dims, i => {
    let v = x.data[i];
    if (to === "string") {
      if (v === Infinity || v === -Infinity) return v > 0 ? "INF" : "-INF";
      return String(v);
    }
    if (typeof v === "string") {
      if (isBig(to) && /^[+-]?\d+$/.test(v)) return BigInt(v);
      v = /^[+]?inf$/i.test(v) ? Infinity : /^-inf$/i.test(v) ? -Infinity : Number(v);
    }
    if (to === "bool") return Number(v !== 0 && v !== 0n);
    if (typeof v === "bigint" && !isBig(to) && !to.includes("float")) return Number(BigInt.asUintN(32, v));
    return v;
  });
}

function clip(ctx: Context): Tensor {
  const x = ctx.input();
  const bounds = ctx.inputs.slice(1);
  if (bounds.some(t => t && (t.type !== x.type || t.dims.length))) throw new Error("Clip bounds must be matching scalars");
  const min = bounds[0]?.data[0] ?? ctx.float("min", -Infinity);
  const max = bounds[1]?.data[0] ?? ctx.float("max", Infinity);
  return generate(x.type, x.dims, i => {
    const v = x.data[i];
    const lower = v < min ? min : v;
    return lower > max ? max : lower;
  });
}

function binary(fn: (a: Scalar, b: Scalar) => Scalar, bool = false): Kernel {
  return ctx => {
    const a = ctx.input(), b = ctx.input(1);
    if (a.type !== b.type && ctx.op !== "Pow") throw new Error(`${ctx.op} expects matching input types`);
    const dims = broadcast([a.dims, b.dims]);
    const left = broadcastIndex(a.dims, dims), right = broadcastIndex(b.dims, dims);
    return generate(bool ? "bool" : a.type, dims, i => fn(a.data[left(i)], b.data[right(i)]));
  };
}

function arithmetic(ctx: Context): Tensor | Tensor[] {
  const type = ctx.input().type;
  const fmod = ctx.int("fmod", 0);
  const integral = !type.includes("float");
  return binary((a, b) => {
    if (typeof a === "bigint" && typeof b === "bigint") {
      switch (ctx.op) {
        case "Add": return a + b;
        case "Sub": return a - b;
        case "Mul": return a * b;
        case "Div": return a / b;
        case "Mod": {
          const r = a % b;
          return !fmod && r !== 0n && (r < 0n) !== (b < 0n) ? r + b : r;
        }
      }
    }
    const x = Number(a), y = Number(b);
    switch (ctx.op) {
      case "Add": return x + y;
      case "Sub": return x - y;
      case "Mul": return integral ? Math.imul(x, y) : x * y;
      case "Div":
        if (integral && y === 0) throw new Error("Integer division by zero");
        return x / y;
      case "Mod": {
        if (integral && y === 0) throw new Error("Integer modulo by zero");
        const r = x % y;
        if (fmod || Number.isNaN(r)) return r;
        if (r === 0) return y < 0 ? -0 : 0;
        return (r < 0) !== (y < 0) ? r + y : r;
      }
      case "Pow": {
        if (!integral || y < 0 || !Number.isInteger(y)) return x ** y;
        // Exponentiation by squaring, keeping only bits used by the result.
        let p = 1n, base = BigInt(a), exp = BigInt(b);
        while (exp > 0n) {
          if (exp & 1n) p = BigInt.asUintN(64, p * base);
          exp >>= 1n;
          base = BigInt.asUintN(64, base * base);
        }
        return isBig(type) ? p : Number(BigInt.asUintN(32, p));
      }
      default: throw new Error(`Unsupported arithmetic operator ${ctx.op}`);
    }
  })(ctx);
}

function variadic(ctx: Context): Tensor {
  const xs = ctx.matching();
  const dims = broadcast(xs.map(x => x.dims));
  const indices = xs.map(x => broadcastIndex(x.dims, dims));
  return generate(xs[0].type, dims, i => {
    let v = xs[0].data[indices[0](i)];
    for (let j = 1; j < xs.length; j++) {
      const next = xs[j].data[indices[j](i)];
      if (ctx.op === "Min") v = next < v || Number.isNaN(next) ? next : v;
      else if (ctx.op === "Max") v = next > v || Number.isNaN(next) ? next : v;
      else v = typeof v === "bigint" ? v + BigInt(next) : Number(v) + Number(next);
    }
    return ctx.op === "Mean" ? Number(v) / xs.length : v;
  });
}

function where(ctx: Context): Tensor {
  const condition = ctx.input();
  if (condition.type !== "bool") throw new Error("Where requires a boolean condition");
  const [yes, no] = ctx.matching(1);
  const dims = broadcast([condition.dims, yes.dims, no.dims]);
  const [c, y, n] = [condition, yes, no].map(x => broadcastIndex(x.dims, dims));
  return generate(yes.type, dims, i => condition.data[c(i)] ? yes.data[y(i)] : no.data[n(i)]);
}

function preciseUnary(ctx: Context): Tensor {
  const x = ctx.input();
  return generate(x.type, x.dims, i => {
    const v = x.data[i];
    if (ctx.op === "Relu") return Number(v) < 0 ? 0 : v;
    if (ctx.op === "Abs" && Number(v) > 0) return v;
    return typeof v === "bigint" ? -v : ctx.op === "Abs" ? Math.abs(Number(v)) : -Number(v);
  });
}

export const elementwise: Record<string, Kernel> = {
  Identity: ctx => ctx.input(), Cast: cast, CastLike: cast, Clip: clip, Where: where,
  Add: arithmetic, Sub: arithmetic, Mul: arithmetic, Div: arithmetic, Mod: arithmetic, Pow: arithmetic,
  Min: variadic, Max: variadic, Sum: variadic, Mean: variadic,
  Equal: binary((x, y) => Number(x === y), true),
  Less: binary((x, y) => Number(x < y), true),
  LessOrEqual: binary((x, y) => Number(x <= y), true),
  Greater: binary((x, y) => Number(x > y), true),
  GreaterOrEqual: binary((x, y) => Number(x >= y), true),
  And: binary((x, y) => Number(!!x && !!y), true),
  Or: binary((x, y) => Number(!!x || !!y), true),
  Xor: binary((x, y) => Number(!!x !== !!y), true),
  Not: unary(x => Number(!x), "bool"),
  IsNaN: unary(x => Number(Number.isNaN(x)), "bool"),
  IsInf: ctx => {
    const pos = ctx.int("detect_positive", 1), neg = ctx.int("detect_negative", 1);
    return unary(x => x === Infinity ? pos : x === -Infinity ? neg : 0, "bool")(ctx);
  },
  Abs: preciseUnary, Neg: preciseUnary, Relu: preciseUnary, Sign: unary(Math.sign),
  Expm1: unary(Math.expm1), Log1p: unary(Math.log1p),
  Exp: unary(Math.exp), Log: unary(Math.log), Sqrt: unary(Math.sqrt), Reciprocal: unary(x => 1 / x),
  Floor: unary(Math.floor), Ceil: unary(Math.ceil), Round: unary(roundEven), Erf: unary(erf),
  Cos: unary(Math.cos), Sin: unary(Math.sin), Tan: unary(Math.tan), Tanh: unary(Math.tanh),
  Cosh: unary(Math.cosh), Sinh: unary(Math.sinh), Acos: unary(Math.acos), Asin: unary(Math.asin),
  Atan: unary(Math.atan), Acosh: unary(Math.acosh), Asinh: unary(Math.asinh), Atanh: unary(Math.atanh),
  Shrink: ctx => {
    const x = ctx.input(), threshold = ctx.float("lambd", 0.5), bias = ctx.float("bias", 0);
    return generate(x.type, x.dims, i => {
      const value = x.data[i], v = Number(value);
      if (typeof value === "bigint" && Number.isInteger(bias)) {
        return v < -threshold ? value + BigInt(bias) : v > threshold ? value - BigInt(bias) : 0n;
      }
      return v < -threshold ? v + bias : v > threshold ? v - bias : 0;
    });
  },
  Sigmoid: unary(x => 1 / (1 + Math.exp(-x))),
  HardSigmoid: activation((x, a, b) => Math.max(0, Math.min(1, a * x + b)), 0.2, 0.5),
  HardSwish: unary(x => x * Math.max(0, Math.min(1, x / 6 + 0.5))),
  Softplus: unary(softplus), Softsign: unary(x => x / (1 + Math.abs(x))),
  Mish: unary(x => x * Math.tanh(softplus(x))), Gelu: gelu,
  LeakyRelu: activation((x, a) => x < 0 ? a * x : x, 0.01),
  ThresholdedRelu: activation((x, a) => x > a ? x : 0, 1),
  Elu: activation((x, a) => x < 0 ? a * Math.expm1(x) : x, 1),
  Selu: activation((x, a, g) => g * (x < 0 ? a * Math.expm1(x) : x), 1.6732631921768188, 1.0507010221481323),
};
