# ONNX TypeScript - Validate and run ONNX models in Node.js and browsers

Inspect, validate and run [ONNX model graphs](https://onnx.ai/onnx/repo-docs/IR.html) in Node.js and browsers. The package includes a TypeScript CPU executor, a Node.js CLI and an adapter for ONNX Runtime.

Node.js 20+ · ES modules · [Quick start](#try-the-classifier) · [Install from source](#install-from-source) · [CLI](#inspect-and-validate-a-file) · [Features and compatibility](https://github.com/Lakehouse-Typescript/onnx-typescript/blob/main/FEATURES.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Try the classifier

From this checkout, install the dependencies and run the example.

```sh
npm ci
npm run demo
```

The [sample model](examples/classifier.onnx) compares pairs of numbers. It computes two scores, adds a bias, applies Softmax and selects the larger probability. The pairs `[2, 1]` and `[0, 2]` produce labels `0` and `1`.

## Inspect and validate a file

After building the package, run these commands from the project directory. Installing the package also puts `onnx-ts` on the command path.

```sh
node dist/cli.js inspect examples/classifier.onnx
node dist/cli.js validate examples/classifier.onnx --json
node dist/cli.js run examples/classifier.onnx examples/feeds.json
node dist/cli.js run examples/classifier.onnx examples/feeds.json --fetch logits
```

`inspect` prints the graph in evaluation order. Add `--json` for model metadata, operator counts, shapes, attributes and initializer summaries. `validate` returns exit status 0 for a valid graph and 1 for errors. Each diagnostic includes a code, a path and a message.

`run` reads a [JSON object of named tensors](examples/feeds.json). Pass `-` as the feeds path to read from standard input. Use decimal strings for 64-bit integers, including values outside the JavaScript safe integer range. Repeat `--fetch` to read several graph values. For external weights, supply each file explicitly with `--external weights.bin=./weights.bin`.

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `onnx-ts`.

Try `node dist/cli.js inspect examples/classifier.onnx --json` to find the names and shapes of the outputs. Pass a name to `run` with `--fetch` to inspect that value.

## Use the library

```ts
import { readFile } from "node:fs/promises";
import { createSession, decodeModel, inspectModel, Tensor, validateModel } from "onnx-typescript";

const model = decodeModel(await readFile("examples/classifier.onnx"));
const { graph } = inspectModel(model);
console.log(graph.inputs, graph.outputs, graph.operators);

const report = validateModel(model);
if (!report.valid) throw new Error(JSON.stringify(report.errors));

const session = createSession(model);
const features = new Tensor("float32", [2, 1, 0, 2], [2, 2]);
const { probabilities, label } = session.run({ features });
console.log([...probabilities.data], [...label.data]);

const { logits } = session.run({ features }, ["logits"]);
console.log([...logits.data]); // [1, -1, -2, 2]
```

The same API works in a browser. Obtain model bytes with `await file.arrayBuffer()` or `await response.arrayBuffer()`. For a single prediction use `runModel(bytes, feeds)`. For repeated predictions, `createSession` validates the graph once and caches weights. Keep the model and external buffers unchanged for the life of the session.

## Score records or Arrow batches

With the classifier above, map the two columns to its `features` tensor in training order. Reuse the same function for records, an `arrow-typescript` table or each record batch in a stream.

```ts
import { createTableFeeds } from "onnx-typescript";

const feeds = createTableFeeds(model, { columns: { features: ["weight", "price"] } });
const rows = [{ price: 1, weight: 2 }, { price: 2, weight: 0 }];
console.log([...session.run(feeds(rows)).label.data]); // [0n, 1n]
```

For a model with one input per feature, use `createTableFeeds(model)` to match columns by name. See [table inputs](FEATURES.md#table-inputs) for types and missing values.

## Model formats

| Format | Read | Write |
| --- | --- | --- |
| Binary ONNX | `decodeModel(bytes)` | `encodeModel(model)` |
| Protobuf JSON | `modelFromJson(objectOrString)` | `modelToJson(model)` |
| Protobuf TextFormat | `modelFromText(text)` | `modelToText(model)` |

The CLI accepts `.onnx`, `.json` and `.pbtxt` files. The `onnx-typescript/proto` entry point exports the generated protobuf types and codecs. The binary API uses `bigint` for 64-bit fields. The JSON representation uses decimal strings.

For external data, pass an object keyed by the location recorded in each tensor. The CPU session reads the declared byte offsets and lengths from those buffers.

```ts
const session = createSession(model, {
  externalData: { "weights.bin": await readFile("weights.bin") },
});
```

## Run with ONNX Runtime

Use the optional adapter to access the kernels and execution providers in your chosen runtime. Install `onnxruntime-node` for Node.js or `onnxruntime-web` for a browser. The adapter takes the module as an argument and forwards session options.

```ts
import * as ort from "onnxruntime-node";
import { createRuntimeSession, Tensor } from "onnx-typescript";

const session = await createRuntimeSession(model, ort, { executionProviders: ["cpu"] });
try {
  const features = new Tensor("float32", [2, 1], [1, 2]);
  const { label } = await session.run({ features });
  console.log(label.data[0]); // 0n
} finally {
  await session.release();
}
```

## Install from source

### Run the local CLI

After `npm install` and `npm run build` in the repository root, use these commands to see the options and version for `onnx-ts`.

```sh
npm run --silent cli -- --help
npm run --silent cli -- --version
```

### Test the npm archive

Pack the checkout and install the archive in a temporary project. The final command prints the version of `onnx-ts` from that project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/onnx-ts" --version
```

## Development

Run `npm test` for the local regression suite and `npm run typecheck` for strict TypeScript checks. Use `npm pack` to produce an installable archive. The [reference guide](reference/README.md) explains how to regenerate the bindings and run the upstream checks locally.
