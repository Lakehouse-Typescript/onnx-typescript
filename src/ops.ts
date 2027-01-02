import type { NodeProto } from "./generated/onnx-ml_pb.js";
import type { Tensor } from "./tensor.js";
import { Context } from "./ops/common.js";
import { createKernelRegistry } from "./ops/registry.js";
import { elementwise } from "./ops/elementwise.js";
import { layout } from "./ops/layout.js";
import { indexing } from "./ops/indexing.js";
import { linalg } from "./ops/linalg.js";
import { neural } from "./neural.js";
import { reductions } from "./ops/reduce.js";

const kernels = createKernelRegistry(elementwise, layout, indexing, linalg, reductions, neural);

export const supportedOperators: readonly string[] = Object.freeze([...kernels.keys()].sort());

export function executeOperator(node: NodeProto, inputs: (Tensor | undefined)[], opset: number): Tensor[] {
  const context = new Context(node, inputs, opset);
  const kernel = kernels.get(context.op);
  if (!kernel) throw new Error(`Unsupported operator ${context.op} at opset ${opset}`);
  const output = kernel(context);
  return Array.isArray(output) ? output : [output];
}
