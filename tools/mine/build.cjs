// Reuse the pinned client's own loader and writer locally. No trace is read here.
"use strict";
const fs = require("node:fs");
const { join, resolve } = require("node:path");
const { createHash } = require("node:crypto");
const assert = require("node:assert/strict");
const [client, modules, sim] = process.argv.slice(2).map((p) => resolve(p));
const sha = (value) => createHash("sha256").update(value).digest("hex");
const read = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const sources = {
  "sim/native-dump.mjs": "1305b9b7025cc527e888f430da6963d9399c1de9749cabbd9aaa7f6271741fc0",
  "sim/mine_R05-track.1s": "dae905819ade7f0a9a38d9dedd8948af0e475d60f181de8d10da799caae16e3b",
};
const quiet = () => {
  throw Error("offline only");
};
globalThis.fetch = quiet;
globalThis.WebSocket = class {
  constructor() {
    quiet();
  }
};
async function bundle(entry) {
  const esbuild = require(join(modules, "esbuild"));
  const opts = {
    absWorkingDir: client,
    stdin: { contents: entry, resolveDir: client, loader: "ts" },
    nodePaths: [modules],
    platform: "node",
    format: "cjs",
    target: "node22",
    bundle: true,
    write: false,
    logLevel: "silent",
    loader: { ".csv": "text", ".xml": "text", ".txt": "text", ".kml": "text" },
    plugins: [
      {
        name: "local-text",
        setup(b) {
          b.onResolve({ filter: /\?(raw|url)$/ }, (a) => ({
            namespace: "text",
            path: resolve(a.resolveDir, a.path.split("?")[0]),
          }));
          b.onLoad({ filter: /.*/, namespace: "text" }, (a) => ({
            contents: fs.readFileSync(a.path),
            loader: "text",
          }));
        },
      },
    ],
  };
  let result;
  try {
    result = await esbuild.build(opts);
  } finally {
    esbuild.stop();
  }
  const mod = { exports: {} };
  new Function("require", "module", "exports", result.outputFiles[0].text)(
    require,
    mod,
    mod.exports,
  );
  return mod.exports;
}

async function main() {
  const original = fs.readFileSync(join(sim, "mine_R05-1449.kns"));
  assert.equal(
    sha(original),
    "79826eb624b427692ff6015c9e7e38621695814612456beb6452a9648a3473b7",
    "stock scene differs",
  );
  const api = await bundle(fs.readFileSync(join(__dirname, "page.ts"), "utf8"));
  const ctx = { sim, sha, sources, read };
  const state = await api.page(ctx);
  const bytes = require("./surfaces.cjs").convert(ctx, state, original);
  assert.equal(
    sha(bytes),
    "46d38ddb711b44e1cc5d4bf787a6fa38c786d087a0e3122ef42779193e702d4c",
    "page scene differs",
  );
  fs.writeFileSync(join(sim, "mine_R05-1449.page.kns"), bytes, { flag: "wx" });
}
main().catch((e) => {
  console.error(e.errors?.slice(0, 3) || e.stack);
  process.exitCode = 2;
});
