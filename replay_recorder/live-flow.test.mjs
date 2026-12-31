import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { callBridge } from "./live-connection.js";
import { LiveFlow } from "./live-flow.js";
import { tileCatalog } from "./recording.js";
import { featureAt } from "./feature-geometry.js";

function snapshot(phase, key, overrides = {}) {
  const tile = phase === "tile";
  return {
    decisionKey: key, positionKey: key, stage: null,
    frame: { phase, supported: true, tableId: "123", viewerId: "1", activePlayer: "1", ownTurn: true,
      heldTileId: tile ? 27 : null, activeTileId: tile ? 27 : null, pile: 68, placed: [], meeples: [],
      players: [{ id: "1", count: tile ? 1 : 0, score: 0, reserve: 7 }],
      meepleOptions: { pass: true }, ...overrides },
  };
}

function setup(read, click = async () => {}, bridge = async () => ({})) {
  let time = 0;
  const controller = new AbortController();
  const flow = new LiveFlow({ read, click }, bridge, controller.signal, () => {}, {
    now: () => time, wait: async (_, milliseconds) => { time += milliseconds; }
  });
  return { flow, elapsed: () => time, controller };
}

test("the test catalog is the catalog the extension sends", async () => {
  const fixture = await readFile(new URL("../bga_live/test_catalog.json", import.meta.url), "utf8");
  assert.deepEqual(JSON.parse(fixture), tileCatalog);
});

test("the supplied BGA spot centers map to field, road, city, and monastery", () => {
  assert.equal(featureAt(61, 0, 15.73, 16.85), "f3");
  assert.equal(featureAt(61, 0, 12.36, 48.31), "r3");
  assert.equal(featureAt(37, 2, 53.93, 91.01), "c0");
  assert.equal(featureAt(65, 0, 47.19, 50.56), "m0");
});

test("settling restarts for each change and ignores the updating and scoring frames", async () => {
  const after = snapshot("tile", "after");
  const frames = [snapshot("tile", "initial"), snapshot("busy", "updating"),
    snapshot("busy", "scoring"), snapshot("tile", "still-scoring"), after];
  const { flow, elapsed } = setup(async () => frames.shift() ?? after);
  assert.equal((await flow.settled()).decisionKey, "after");
  assert.equal(elapsed(), 2500);
});

test("a stale suggestion is rejected before any browser click", async () => {
  const before = snapshot("tile", "old");
  const after = snapshot("tile", "new");
  const { flow } = setup(async () => after, async () => assert.fail("stale click"), async () => ({
    decisionKey: "old", move: { kind: "tile" }
  }));
  await assert.rejects(flow.suggest(before, "1"), /suggestion expired/);
  await assert.rejects(flow.command(before, { kind: "tile" }, "1"), /suggestion expired/);
});

test("the side panel accepts a bridge result after more than 30 seconds", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  t.mock.method(globalThis, "fetch", (_url, { signal }) => new Promise((resolve, reject) => {
    signal.addEventListener("abort", () => reject(signal.reason), { once: true });
    setTimeout(() => resolve({ ok: true, json: async () => ({ decisionKey: "slow" }) }), 60_000);
  }));
  const reply = callBridge("/decision", { decisionKey: "slow" }, new AbortController().signal);
  t.mock.timers.tick(60_000);
  assert.deepEqual(await reply, { decisionKey: "slow" });
});

test("Stop cancels a pending bridge request", async t => {
  const controller = new AbortController();
  t.mock.method(globalThis, "fetch", (_url, { signal }) => new Promise((_, reject) => {
    signal.addEventListener("abort", () => reject(signal.reason), { once: true });
  }));
  const reply = callBridge("/decision", {}, controller.signal);
  controller.abort();
  await assert.rejects(reply, { name: "AbortError" });
});

test("stages, rotates once, confirms once, then verifies the settled meeple phase", async () => {
  const operations = [];
  const before = snapshot("tile", "tile");
  let current = before;
  const move = { kind: "tile", tileId: 27, x: 1, y: -1, turns: [1] };
  const { flow } = setup(async () => current, async (_packet, operation) => {
    operations.push(operation);
    if (operation === "stage") current = { ...before, decisionKey: "staged", rotate: true,
      stage: { id: 27, x: 1, y: -1, turns: 0 } };
    if (operation === "rotate") current = { ...current, decisionKey: "rotated", stage: { ...current.stage, turns: 1 } };
    if (operation === "confirmTile") current = snapshot("meeple", "meeple");
  }, async (route, payload) => {
    assert.equal(route, "/verify");
    assert.equal(payload.command, move);
    assert.equal(payload.frame.phase, "meeple");
    return { message: "Tile placement verified" };
  });
  assert.equal((await flow.command(before, move, "1")).verification.message, "Tile placement verified");
  assert.deepEqual(operations, ["stage", "rotate", "confirmTile"]);
});

test("an unacknowledged submission times out without another click", async () => {
  const before = snapshot("meeple", "meeple");
  let sent = 0;
  const { flow } = setup(async () => before, async () => { sent++; });
  await assert.rejects(flow.command(before, { kind: "pass" }, "1"), /expected settled position/);
  assert.equal(sent, 1);
});

test("Stop cancels active polling", async () => {
  const { flow, controller } = setup(async () => {
    controller.abort();
    return snapshot("tile", "tile");
  });
  await assert.rejects(flow.settled(), { name: "AbortError" });
});
