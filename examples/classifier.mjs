// Run `npm run demo` from the repository root.

import { readFile } from "node:fs/promises";
import { createSession, decodeModel, inspectModel, Tensor } from "onnx-typescript";

const bytes = await readFile(new URL("./classifier.onnx", import.meta.url));
const model = decodeModel(bytes);
const { graph } = inspectModel(model);
console.log(graph.name, graph.operators);

const session = createSession(model);
const features = new Tensor("float32", [2, 1, 0, 2], [2, 2]);
const { probabilities, label } = session.run({ features });
console.log("Probabilities", [...probabilities.data]);
console.log("Labels", [...label.data]);
