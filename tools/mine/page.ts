// Read the actual release surfaces without running a vehicle or consulting any input stream.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { W1, y9, mo, Fl, NG } from "./src/generated/formats.js";
import { Eg as routeKind } from "./src/generated/vehicle.js";
import { _L as Track } from "./src/generated/world.js";
import { extractTrackRoute, itemGameOnly } from "./src/resources/track-model-admission";
import { admitMovingObstacle } from "./src/resources/moving-obstacle";
import { movableObjectType } from "./src/vehicle/track-object-admission";
import {
  isMovableRoad,
  roadDescriptorIssue,
  staticRoadIssue,
} from "./src/resources/track-road-descriptor";
import { StaticTrackSurface } from "./src/world/static-track-surface";

export async function page({ sim, read, sha, sources }) {
  const meta = read(join(sim, "mine_R05-track.json"));
  const bytes = readFileSync(join(sim, "mine_R05-track.1s"));
  assert.equal(sha(bytes), sources["sim/mine_R05-track.1s"]);
  const model = y9(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  const road = extractTrackRoute(model, "time-attack", {
    forceReverse: false,
    consistentUvTangents: false,
  });
  assert.equal(model.root.kind, "track");
  assert.equal(road.sections.length, 284);
  assert.equal(road.runtimeIssues.length, 0);
  for (const o of model.root.trackObjects) {
    if (o.kind !== "ToMovableObject" || itemGameOnly(o) || movableObjectType(o) === "itemCube")
      continue;
    const a = admitMovingObstacle(o);
    assert(a.status === "admit" && a.collisionTriangleCount === 0, "unexpected obstacle");
  }
  // Same two predicates and original traversal order as loadTrackMap.
  const moving = road.deferredRoadTriangles.filter(
    (t) => mo(t.roadDescriptor) && !Fl(t.roadDescriptor, t.origin.mesh),
  );
  const problems = road.roadIssues.filter((t) => NG(t.descriptor, t.mesh));
  assert.equal(moving.length, road.deferredRoadTriangles.length);
  assert.equal(problems.length, 0);
  const groups = new Map();
  for (const t of moving) {
    const ref = t.origin.mesh;
    if (!groups.has(ref)) {
      const lineage = [],
        seen = new Set();
      for (let m = ref; m; m = m.parent) {
        assert(!seen.has(m));
        seen.add(m);
        assert(["Relement", "ReTriList", "ReTriStrip"].includes(m.node.className));
        for (const k of [0, 1, 2])
          assert(m.node.slotOccurrences?.[k] == null && m.node.slots?.[k] == null, "animated road");
        lineage.push({ name: m.node.name, nodeClass: m.node.className });
      }
      groups.set(ref, { mesh: ref.node.name, triangles: 0, lineage });
    }
    groups.get(ref).triangles++;
  }
  assert.deepEqual(meta.roadAdmission, {
    version: "stationary-v1",
    admitted: [...groups.values()].map(({ mesh, triangles }) => ({ mesh, triangles })),
    rejected: [],
    deferredTriangles: 0,
    descriptorIssues: 0,
  });
  const render = await W1(
    model,
    undefined,
    meta.track,
    () => assert.fail("unexpected texture request"),
    { environment: {}, matrixOnlyRoots: [model.root.scene], advanceEnvironment: false },
  );
  const world = new Track(
    {
      ...road,
      resourceVersion: "p3553",
      trackId: meta.track,
      lapTarget: meta.laps,
      movingRoadTriangles: moving,
      roadIssues: problems,
      deferredRoadTriangles: [],
    },
    render.object,
    render,
  );
  assert.equal(world.movingSurface.triangles.length, moving.length);
  assert.equal(world.surface.triangles.length, road.collisionTriangles.length);
  assert.equal(world.surface.obbIgnored, undefined);
  assert.equal(world.obstacleSurface, undefined);
  world.resetRender(0);
  world.updateMovingRoads(0);
  const live = world.movingSurface.triangles;
  for (const [mesh, entry] of groups)
    entry.matrix = Array.from(render.clientWorldElements(mesh.node));
  const src = readFileSync(join(sim, "native-dump.mjs"));
  assert.equal(sha(src), sources["sim/native-dump.mjs"]);
  const text = src.toString("utf8"),
    a = text.indexOf("\n// stationary-roads.ts\n"),
    b = text.indexOf("\n// src/formula/formula-original-data.json\n", a);
  assert(a > 0 && b > a);
  const admit = new Function(
    "isMovableRoad",
    "roadDescriptorIssue",
    "staticRoadIssue",
    `${text.slice(a, b)}\nreturn admitStationaryRoads`,
  )(isMovableRoad, roadDescriptorIssue, staticRoadIssue);
  // Only use the pinned native projection to index the extra faces for KNS.
  // The page world retains both surfaces, including every original descriptor.
  function movingGrid(input) {
    const result = admit({ ...road, deferredRoadTriangles: input, collisionTriangles: [] });
    assert.deepEqual(result.admitted, meta.roadAdmission.admitted);
    assert.deepEqual(result.rejected, []);
    assert.equal(result.road.collisionTriangles.length, input.length);
    assert(!result.road.deferredRoadTriangles.length && !result.road.roadIssues.length);
    return new StaticTrackSurface(
      result.road.collisionTriangles,
      world.triangleObbQuery,
      world.surface.dependencies,
    );
  }
  const c = text.indexOf("\n// src/resources/track-course-graph.ts\n");
  const d = text.indexOf("\n// src/resources/track-road-descriptor.ts\n", c + 1);
  assert(c > 0 && d > c);
  const originalGraph = new Function(`${text.slice(c, d)}\nreturn buildTrackCourseGraph`)()(
    model.root.trackObjects,
    false,
  );
  return { world, road, routeKind, originalGraph, moving, live, groups, movingGrid };
}
