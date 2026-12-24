// Serialize page.sections directly, without sorting or referencing the index crosswalk.
// Regenerate only the corresponding derived INFO with the stock dump routines.
"use strict";
const fs = require("node:fs"),
  { join } = require("node:path"),
  assert = require("node:assert/strict");
function serialize(ctx, state, old, precision, off, extra) {
  const { world, originalGraph, road } = state;
  const { sha, sim } = ctx;
  const raw = fs.readFileSync(join(sim, "native-dump.mjs"));
  assert.equal(sha(raw), ctx.sources["sim/native-dump.mjs"]);
  const text = raw.toString("utf8");
  function part(start, end) {
    const i = text.indexOf(`\n${start}`),
      j = text.indexOf(`\n${end}`, i + 1);
    assert(i >= 0 && j > i, `missing dump function: ${start}`);
    const source = text.slice(i, j);
    return source;
  }
  const setup =
    part("var Writer = class {", "var out = process.argv[2];") +
    part("// route-shortcuts.ts", "// stationary-roads.ts") +
    part("// finish-context.ts", "// rail-config.ts");
  const sectionWriter = part("var KIND = { rail:", "var data2 = world2.data;");
  const infoWriter = part("var n = sections.length;", "var ksv = ksvReference;");
  const run = new Function(
    "world2",
    "routeSurfaceKind",
    setup +
      "\nvar info = buildTrackInfo({road:world2.data, world:world2,trackId:'mine_R05'},false);" +
      "\nvar w=new Writer();" +
      sectionWriter +
      "\nconst sect=w.bytes();w=new Writer();" +
      infoWriter +
      "\nreturn {sect,info:w.bytes(),startCount:info.starts.length};",
  );
  const kind = state.routeKind;
  // Each height lookup returns a fraction only. The original page query
  // includes all moving faces. No vehicle, trainer or command line is run.
  const base = run(
    {
      data: originalGraph,
      sections: originalGraph.sections,
      surface: {
        queryBest: (p, d, all) =>
          Math.min(world.surface.queryBest(p, d, all), extra.queryBest(p, d, all)),
      },
    },
    kind,
  );
  const page = run(
    {
      data: road,
      sections: world.sections,
      surface: {
        queryBest: (p, d, all) => world.rayQuery(p, d, all)?.fraction ?? Infinity,
      },
    },
    kind,
  );
  assert(base.sect.equals(old.subarray(off.SECT, off.WRLD)), "base SECT did not round trip");
  assert(base.info.equals(old.subarray(off.INFO, off.KSVR)), "base INFO did not round trip");
  assert.deepEqual(
    [originalGraph.firstSection, originalGraph.lastSection, originalGraph.start],
    [road.firstSection, road.lastSection, road.start],
  );
  const bytes = Buffer.concat([
    precision.subarray(0, off.SECT),
    page.sect,
    old.subarray(off.WRLD, off.INFO),
    page.info,
    old.subarray(off.KSVR),
  ]);
  return bytes;
}
module.exports = { serialize };
