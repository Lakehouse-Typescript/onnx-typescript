import type { Kernel } from "./common.js";

export function createKernelRegistry(...families: Readonly<Record<string, Kernel>>[]): ReadonlyMap<string, Kernel> {
  const kernels = new Map<string, Kernel>();
  for (const family of families) {
    for (const [name, kernel] of Object.entries(family)) {
      if (kernels.has(name)) throw new Error(`Duplicate operator kernel: ${name}`);
      kernels.set(name, kernel);
    }
  }
  return kernels;
}
