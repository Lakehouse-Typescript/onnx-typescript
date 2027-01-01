import { asModel, encodeModel, type ModelSource } from "./model.js";
import type { Feeds, Outputs } from "./session.js";
import { Tensor, decodeHalf, encodeHalf, type DataType, type TensorData } from "./tensor.js";
import { checkModel } from "./validate.js";

export interface RuntimeTensor {
  readonly type: string;
  readonly dims: readonly number[];
  readonly data: TensorData;
  getData?(): Promise<TensorData>;
  dispose?(): void;
}

export interface BackendSession {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Readonly<Record<string, RuntimeTensor>>): Promise<Readonly<Record<string, RuntimeTensor>>>;
  release(): Promise<void>;
}

/** The subset of the ONNX Runtime JavaScript API used by this adapter. */
export interface RuntimeModule<Options = object> {
  readonly Tensor: new (type: Exclude<DataType, "bfloat16">, data: TensorData, dims: readonly number[]) => RuntimeTensor;
  readonly InferenceSession: {
    create(model: Uint8Array, options?: Options): Promise<BackendSession>;
  };
}

export interface RuntimeSession {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds?: Feeds): Promise<Outputs>;
  /** Finish outstanding runs and free the backend session. */
  release(): Promise<void>;
}

async function readOutput(value: RuntimeTensor): Promise<Tensor> {
  const data = value.getData ? await value.getData() : value.data;
  // Older engines store binary16 bit patterns in Uint16Array. Modern ones can return Float16Array.
  const decoded = value.type === "float16" && data instanceof Uint16Array ? decodeHalf("float16", data) : data;
  return new Tensor(value.type as DataType, decoded, value.dims);
}

/** Use a caller-provided onnxruntime-node or onnxruntime-web module and its session options. */
export async function createRuntimeSession<Options>(
  source: ModelSource,
  runtime: RuntimeModule<Options>,
  options?: Options,
): Promise<RuntimeSession> {
  const model = asModel(source);
  checkModel(model);
  const bytes = source instanceof Uint8Array ? source
    : source instanceof ArrayBuffer ? new Uint8Array(source) : encodeModel(model);
  const backend = await runtime.InferenceSession.create(bytes, options);
  const inputNames = Object.freeze([...backend.inputNames]);
  const outputNames = Object.freeze([...backend.outputNames]);
  const active = new Set<Promise<Outputs>>();
  let released: Promise<void> | undefined;

  async function execute(feeds: Feeds): Promise<Outputs> {
    const inputs: Record<string, RuntimeTensor> = Object.create(null);
    let results: Readonly<Record<string, RuntimeTensor>> = {};
    try {
      for (const [name, tensor] of Object.entries(feeds)) {
        if (!inputNames.includes(name)) throw new Error(`Unknown input "${name}".`);
        if (!(tensor instanceof Tensor)) throw new TypeError(`Input "${name}" must be a Tensor.`);
        const { type, data, dims } = tensor;
        if (type === "bfloat16") throw new TypeError("ONNX Runtime JavaScript does not support bfloat16 feeds.");
        const storage = type === "float16" ? encodeHalf(type, data as Float32Array) : data;
        const input = new runtime.Tensor(type, storage, dims);
        // Node-API reads binary16 words through Uint16Array, even when the JS binding
        // automatically reinterprets the supplied buffer as a native Float16Array.
        if (type === "float16" && !(input.data instanceof Uint16Array) && "listSupportedBackends" in runtime) {
          Object.defineProperty(input, "data", { value: storage, configurable: true });
        }
        inputs[name] = input;
      }
      results = await backend.run(inputs);
      const entries: [string, Tensor][] = [];
      for (const name of outputNames) {
        if (!Object.hasOwn(results, name)) throw new Error(`Missing runtime output "${name}".`);
        entries.push([name, await readOutput(results[name])]);
      }
      return Object.fromEntries(entries);
    } finally {
      const tensors = new Set([...Object.values(inputs), ...Object.values(results)]);
      for (const tensor of tensors) tensor.dispose?.();
    }
  }

  return {
    inputNames,
    outputNames,
    async run(feeds = {}) {
      if (released) throw new Error("The runtime session has been released.");
      const operation = execute(feeds);
      active.add(operation);
      try {
        return await operation;
      } finally {
        active.delete(operation);
      }
    },
    release() {
      return released ??= Promise.allSettled(active).then(() => backend.release());
    },
  };
}
