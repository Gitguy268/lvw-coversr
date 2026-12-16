// Times 300→1200 px inference with onnxruntime-web on WebGPU in Playwright Chromium.
// usage: node bench.mjs model.onnx [more.onnx ...]
import { chromium } from "playwright";
import { readFileSync } from "node:fs";
import { resolve, basename } from "node:path";

const dist = resolve(import.meta.dirname, "node_modules/onnxruntime-web/dist");
const models = process.argv.slice(2);
const browser = await chromium.launch({ channel: "chromium", args: ["--enable-unsafe-webgpu", "--use-angle=metal", "--enable-features=Vulkan"] });
const page = await browser.newPage();
await page.route("http://localhost:9/**", (route) => {
  const p = new URL(route.request().url()).pathname;
  const file = p.startsWith("/ort/") ? `${dist}/${p.slice(5)}` : models.find((m) => "/" + basename(m) === p);
  if (!file) return route.fulfill({ status: 200, contentType: "text/html", body: "<!doctype html><title>bench</title>" });
  const type = file.endsWith(".mjs") ? "text/javascript" : file.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
  route.fulfill({ status: 200, contentType: type, body: readFileSync(file) });
});
page.on("console", (m) => m.type() === "error" && console.error("page:", m.text()));
await page.goto("http://localhost:9/");
const info = await page.evaluate(async () => {
  const a = await navigator.gpu?.requestAdapter();
  return a ? { f16: a.features.has("shader-f16"), vendor: a.info?.vendor, arch: a.info?.architecture } : null;
});
console.log("adapter", JSON.stringify(info), await browser.version());
if (!info) process.exit(1);
for (const m of models) {
  const r = await page.evaluate(async (name) => {
    const ort = await import("/ort/ort.webgpu.min.mjs");
    ort.env.wasm.wasmPaths = "/ort/";
    const s = await ort.InferenceSession.create("/" + name, { executionProviders: ["webgpu"] });
    const x = new ort.Tensor("float32", new Float32Array(3 * 300 * 300).map(Math.random), [1, 3, 300, 300]);
    const times = [];
    for (let i = 0; i < 13; i++) {
      const t = performance.now();
      const o = await s.run({ input: x });
      await o.output.getData(); // includes readback to the CPU
      times.push(performance.now() - t);
      o.output.dispose?.();
    }
    const warm = times.slice(3).sort((a, b) => a - b);
    return { first: times[0], median: warm[5], best: warm[0], dims: (await s.run({ input: x })).output.dims };
  }, basename(m));
  console.log(basename(m), JSON.stringify(r));
}
await browser.close();
