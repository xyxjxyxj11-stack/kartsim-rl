// Translate a locally loaded, stationary time-zero surface. This file contains
// no track data. The reference must round-trip before the page representation is used.
"use strict";
const assert = require("node:assert/strict");
const components = ["a", "b", "c", "normal", "auxiliaryDirection"];
const stride = 172,
  factor = 67108864;
const real = (x) => {
  assert(Number.isFinite(x), "non-finite float");
  return x;
};
const vec = (v) => [real(v.x), real(v.y), real(v.z)];
function values(t) {
  return components.flatMap((k) => vec(t[k]));
}
function height(t) {
  let lo = t.a.y,
    hi = lo;
  if (t.b.y < lo) lo = t.b.y;
  if (t.c.y < lo) lo = t.c.y;
  if (t.b.y > hi) hi = t.b.y;
  if (t.c.y > hi) hi = t.c.y;
  return [lo, hi]; // native-dump min3/max3 preserve the first equal operand.
}
function records(buf) {
  const names = "KNS1 META VEHI VISU DESC TRIS CELL SECT WRLD OBST INFO KSVR SUPP END!".split(" ");
  const offsets = {};
  let previous = -1;
  for (const tag of names) {
    const p = buf.indexOf(tag);
    assert(p > previous && buf.lastIndexOf(tag) === p, `ambiguous KNS block ${tag}`);
    offsets[tag] = p;
    previous = p;
  }
  assert.equal(offsets.KNS1, 0);
  assert.equal(offsets["END!"] + 4, buf.length);
  for (const [tag, n] of Object.entries({
    KNS1: 2,
    OBST: 0,
    SECT: 284,
    INFO: 284,
    KSVR: 0,
    SUPP: 1,
  })) {
    assert.equal(buf.readInt32LE(offsets[tag] + 4), n, tag);
  }
  assert.equal(offsets.CELL, offsets.TRIS + 8 + stride * buf.readInt32LE(offsets.TRIS + 4));
  return offsets;
}
function writer(b, start = 0) {
  let pos = start;
  const i = (x) => {
    assert(Number.isInteger(x));
    pos = b.writeInt32LE(x, pos);
  };
  const f = (x) => {
    pos = b.writeDoubleLE(real(x), pos);
  };
  const tag = (x) => {
    assert.equal(b.write(x, pos, 4, "ascii"), 4);
    pos += 4;
  };
  const str = (s) => {
    i(s.length);
    assert.equal(b.write(s, pos, s.length * 2, "utf16le"), 2 * s.length);
    pos += 2 * s.length;
  };
  const v = (x) => {
    f(x.x);
    f(x.y);
    f(x.z);
  };
  return { i, f, tag, str, v, pos: () => pos };
}
function stable(s) {
  // Observe a separate map instance before any replay exists. The output is
  // fixed by the published time-zero surface, never by a later state.
  const { world, groups, live, moving } = s;
  const readLive = () =>
    live.map((t, j) => {
      assert.equal(t.origin.mesh, moving[j].origin.mesh);
      assert.deepEqual(t.origin.localIndices, moving[j].origin.localIndices);
      assert.equal(t.roadDescriptor, moving[j].roadDescriptor);
      assert.deepEqual(vec(t.auxiliaryDirection), vec(moving[j].auxiliaryDirection));
      assert(vec(t.surfaceVelocity).every((x) => x === 0));
      return values(t);
    });
  const atZero = readLive();
  const probes = [16, 32, 464, 6992, 7000, 7016, 60000, 120000, 240000, 600000];
  for (const ms of probes) {
    world.updateRender(ms);
    world.updateMovingRoads(ms);
    for (const [ref, g] of groups)
      assert.deepEqual(
        Array.from(world.renderScene.clientWorldElements(ref.node)),
        g.matrix,
        "pose changed",
      );
    assert.deepEqual(readLive(), atZero, "cannot represent time-dependent road");
  }
}
function serialize(buf, off, s, live) {
  const st = s.world.surface,
    extra = s.movingGrid(live),
    n = st.triangles.length;
  const triangles = [...st.triangles, ...live];
  assert.equal(triangles.length, buf.readInt32LE(off.TRIS + 4));
  const descriptors = new Map();
  for (const t of triangles)
    if (t.roadDescriptor !== undefined && !descriptors.has(t.roadDescriptor))
      descriptors.set(t.roadDescriptor, descriptors.size);
  const out = Buffer.from(buf);
  out.fill(0, off.DESC, off.SECT);
  const w = writer(out, off.DESC);
  w.tag("DESC");
  w.i(descriptors.size);
  for (const desc of descriptors.keys())
    for (const key of ["surface", "rail"]) {
      const x = desc.road.attributes.find((a) => a.name === key)?.value;
      w.i(+(x !== undefined));
      w.str(x ?? "");
    }
  assert.equal(w.pos(), off.TRIS);
  w.tag("TRIS");
  w.i(triangles.length);
  const lo = new Float64Array(triangles.length),
    hi = new Float64Array(triangles.length);
  for (let idx = 0; idx < triangles.length; idx++) {
    const t = triangles[idx],
      indexed = idx < n ? t : extra.triangles[idx - n];
    if (idx >= n) {
      assert.equal(t.origin.mesh, indexed.origin.mesh);
      assert.deepEqual(values(indexed), values(t));
    }
    for (const k of components) w.v(t[k]);
    w.i(descriptors.get(t.roadDescriptor) ?? -1);
    for (const k of ["minX", "maxX", "minZ", "maxZ"]) w.f(indexed[k]);
    const y = height(t);
    lo[idx] = y[0];
    hi[idx] = y[1];
    w.f(y[0]);
    w.f(y[1]);
  }
  assert.equal(w.pos(), off.CELL);
  const added = [];
  for (const key of extra.cells.keys()) if (!st.cells.has(key)) added.push(key);
  const cellCount = st.cells.size + added.length;
  assert.equal(cellCount, buf.readInt32LE(off.CELL + 4), "new cell topology");
  w.tag("CELL");
  w.i(cellCount);
  const index = new Map(),
    seen = new Uint8Array(live.length);
  function emit(key, statics) {
    const x = Math.round(key / factor),
      y = key - x * factor;
    assert.equal(x * factor + y, key);
    const supplemental = extra.cells.get(key);
    const all = supplemental ? statics.concat(supplemental.map((i) => n + i)) : statics;
    let min = lo[all[0]],
      max = hi[all[0]];
    for (const k of all) {
      if (lo[k] < min) min = lo[k];
      if (hi[k] > max) max = hi[k];
    }
    if (supplemental) {
      index.set(w.pos(), {
        x,
        y,
        members: supplemental.map((i) => n + i),
        staticCount: statics.length,
      });
      for (const k of supplemental) seen[k] = 1;
    }
    w.i(x);
    w.i(y);
    w.f(min);
    w.f(max);
    w.i(all.length);
    for (const k of all) w.i(k);
  }
  for (const [key, rows] of st.cells) emit(key, rows);
  for (const key of added) emit(key, []);
  assert.equal(w.pos(), off.SECT);
  assert(
    seen.every((x) => x === 1),
    "unindexed moving triangle",
  );
  return { out, index, extra };
}

module.exports.convert = (ctx, state, original) => {
  const off = records(original);
  const base = serialize(original, off, state, state.moving);
  assert(base.out.equals(original), "stock collision tables failed to round-trip");
  const page = serialize(original, off, state, state.live);
  assert.deepEqual(page.index, base.index, "cell membership differs");
  const result = require("./section-writer.cjs").serialize(
    ctx,
    state,
    original,
    page.out,
    off,
    base.extra,
  );
  stable(state);
  return result;
};
