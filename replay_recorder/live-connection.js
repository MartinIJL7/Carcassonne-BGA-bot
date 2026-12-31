import { resolveFeatures, tileCatalog } from "./recording.js";

const origin = "http://127.0.0.1:8765";

export function connectLive(chrome, tabId) {
  let connection;
  let lastTable;
  const discards = new Set();
  const send = (frameId, message) => chrome.tabs.sendMessage(tabId, message, { frameId });

  async function discover() {
    const tab = await chrome.tabs.get(tabId);
    const address = new URL(tab.url);
    const bgaHost = address.hostname === "boardgamearena.com" || address.hostname.endsWith(".boardgamearena.com");
    const requestedTable = address.searchParams.get("table");
    if (address.protocol !== "https:" || !bgaHost || !/^\d+$/.test(requestedTable ?? "") || address.searchParams.has("replayFrom")
        || !/^\/(?:tableview|(?:\d+\/)?carcassonne)\/?$/i.test(address.pathname)) {
      throw new Error("Open the side panel on a live BGA Carcassonne table.");
    }
    let injected;
    try {
      injected = await chrome.scripting.executeScript({ target: { tabId, allFrames: true }, files: ["capture.js"] });
    } catch {
      injected = await chrome.scripting.executeScript({ target: { tabId }, files: ["capture.js"] });
    }
    const probes = await Promise.allSettled(injected.map(async ({ frameId }) => ({
      frameId, packet: await send(frameId, { type: "live-probe" })
    })));
    const available = probes.filter(probe => probe.status === "fulfilled").map(probe => probe.value)
      .filter(({ packet }) => !packet?.frame || packet.frame.tableId === requestedTable);
    connection = available.find(({ packet }) => packet?.frame?.viewerId)
      ?? available.find(({ packet }) => packet?.frame);
    if (!connection) {
      const error = available.find(({ packet }) => packet?.error)?.packet.error;
      throw new Error(error ?? "Open an English BGA Carcassonne table where you are playing.");
    }
    return connection.packet;
  }

  return {
    async read() {
      const packet = connection ? await send(connection.frameId, { type: "live-probe" }) : await discover();
      if (packet?.error) throw new Error(packet.error);
      if (!packet?.frame || packet.reader !== connection.packet.reader) throw new Error("The BGA page changed. Reopen the panel.");
      const table = packet.frame.tableId;
      if (lastTable !== undefined && lastTable !== table) throw new Error("The BGA table changed. Reopen the panel.");
      lastTable = table;
      if (!packet.frame.viewerId) throw new Error("BGA did not expose a player seat for this tab.");
      const { phase, placed, meeples } = packet.frame;
      // Partial animation frames supply evidence about a meeple that may immediately score and disappear.
      const usable = placed.filter(point => Number.isInteger(point.turns));
      const resolved = resolveFeatures({ ...packet.frame, placed: usable, meeples,
        meepleOptions: phase === "meeple" ? packet.frame.meepleOptions : null });
      for (const id of resolved.discardedIds) discards.add(id);
      return { ...packet, frame: { ...resolved, placed, discardedIds: [...discards].sort((a, b) => a - b) } };
    },
    async click(packet, operation, move, turns) {
      const result = await send(connection.frameId, { type: "live-click", reader: packet.reader,
        positionKey: packet.positionKey, decisionKey: packet.decisionKey, operation, move, turns });
      if (result !== true) throw new Error(result?.error ?? "BGA did not acknowledge the click.");
    }
  };
}

export async function callBridge(path, data, signal) {
  signal.throwIfAborted();
  let response;
  try {
    response = await fetch(origin + path, { method: "POST", cache: "no-store",
      headers: { "Content-Type": "application/json", "X-Carcassonne-Live": "1" },
      body: JSON.stringify({ ...data, tileCatalog }), signal });
  } catch {
    signal.throwIfAborted();
    throw new Error("Could not reach the local BGA bridge. Start python -m bga_live.");
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? "The local bridge could not verify the position.");
  return result;
}
