#!/usr/bin/env node
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import {
  createSession, inspectModel, modelFromJson, modelFromText,
  Tensor, validateModel, type DataType, type Feeds,
} from "./index.js";

const usage = `Usage:
  onnx-ts inspect MODEL [--json]
  onnx-ts validate MODEL [--json]
  onnx-ts run MODEL [FEEDS.json] [--fetch NAME] [--external LOCATION=FILE]

Options:
  -h, --help  Show this help
  --version   Print the installed version

Example:
  onnx-ts run examples/classifier.onnx examples/feeds.json --fetch logits

MODEL accepts .onnx, .json and .pbtxt. Use - to read feeds from stdin.
Repeat --fetch for intermediate values or --external for separate weight files.
Each feed has a type, a dims array and a flat data array.`;

function summary(model: ReturnType<typeof inspectModel>): string {
  const { graph } = model;
  const format = (v: (typeof graph.outputs)[number]) =>
    `${v.name} ${v.type}[${v.shape?.map(dim => dim ?? "?").join(", ") ?? "?"}]`;
  return [
    `${graph.name}  |  IR ${model.irVersion}  |  ${model.opsets.map(o => (o.domain || "ai.onnx") + " " + o.version).join(", ")}`,
    `${graph.nodeCount} nodes, ${graph.initializers.length + graph.sparseInitializers.length} initializers, ${graph.parameterCount} parameters`,
    ...graph.inputs.map(v => "Input   " + format(v) + (v.hasDefault ? " (default)" : "")),
    ...graph.outputs.map(v => "Output  " + format(v)),
    ...graph.nodes.map(n => `[${n.index}] ${n.domain ? n.domain + "::" : ""}${n.opType}(${n.inputs.join(", ")}) -> ${n.outputs.join(", ")}`),
  ].join("\n");
}

function readFeeds(path: string): Feeds {
  const feeds = JSON.parse(readFileSync(path === "-" ? 0 : path, "utf8"));
  if (!feeds || typeof feeds !== "object" || Array.isArray(feeds)) throw new Error("Expected a JSON object of named tensors.");
  return Object.fromEntries(Object.entries(feeds).map(([name, value]) => {
    const { type, dims, data } = (value ?? {}) as { type: DataType; dims: number[]; data: (string | number | boolean)[] };
    if (!Array.isArray(dims) || !Array.isArray(data)) throw new Error(`"${name}" requires dims and data arrays.`);
    const values = data.map(x => {
      if (typeof x === "string" && (type === "int64" || type === "uint64") && /^-?\d+$/.test(x)) return BigInt(x);
      if (type?.includes("float") && typeof x === "string" && ["NaN", "Infinity", "-Infinity"].includes(x)) return Number(x);
      return x;
    });
    return [name, new Tensor(type, values, dims)];
  }));
}

function main() {
  if (process.argv.length === 3 && process.argv[2] === "--version") {
    const { version } = createRequire(import.meta.url)("../package.json") as { version: string };
    console.log(version);
    return;
  }
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      json: { type: "boolean" }, help: { type: "boolean", short: "h" },
      fetch: { type: "string", multiple: true }, external: { type: "string", multiple: true },
    },
  });
  const [command, path, feeds] = positionals;
  if (values.help || !command) return console.log(usage);
  if (!path || !["inspect", "validate", "run"].includes(command) || positionals.length > 3 ||
      (command !== "run" && (feeds || values.fetch || values.external))) throw new Error(usage);
  const bytes = readFileSync(path);
  const model = path.endsWith(".json") ? modelFromJson(bytes.toString("utf8"))
    : path.endsWith(".pbtxt") ? modelFromText(bytes.toString("utf8")) : bytes;
  if (command === "inspect") {
    const info = inspectModel(model);
    return console.log(values.json ? JSON.stringify(info, null, 2) : summary(info));
  }
  if (command === "validate") {
    const report = validateModel(model);
    if (!report.valid) process.exitCode = 1;
    if (values.json) return console.log(JSON.stringify(report, null, 2));
    for (const d of [...report.errors, ...report.warnings]) console.error(`${d.code} at ${d.path}: ${d.message}`);
    return console.log(`${report.valid ? "Valid" : "Invalid"} model (${report.errors.length} errors, ${report.warnings.length} warnings)`);
  }
  const externalData = Object.fromEntries((values.external ?? []).map(entry => {
    const i = entry.indexOf("=");
    if (i <= 0 || i === entry.length - 1) throw new Error("Use --external LOCATION=FILE.");
    return [entry.slice(0, i), readFileSync(entry.slice(i + 1))];
  }));
  const session = createSession(model, { externalData });
  const result = session.run(feeds ? readFeeds(feeds) : {}, values.fetch);
  const output = Object.fromEntries(Object.entries(result).map(([name, { type, dims, data }]) =>
    [name, { type, dims, data: [...data] }]));
  console.log(JSON.stringify(output, (_, x) =>
    typeof x === "bigint" || (typeof x === "number" && !Number.isFinite(x)) ? String(x) : x, 2));
}

try {
  main();
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  if (error instanceof Error && "code" in error && error.code === "ERR_PARSE_ARGS_UNKNOWN_OPTION") {
    console.error("Run onnx-ts --help for usage.");
  }
  process.exitCode = 1;
}
