import { tileFeatures } from "./feature-catalog.js";
import { featureAt } from "./feature-geometry.js";
import { connectedFeatures, segmentKey } from "./features.js";

export const tileCatalog = Object.fromEntries(Array.from({ length: 72 }, (_, i) => [i + 1, tileFeatures(i + 1, 0)]));

export function resolveFeatures(frame) {
  const tiles = new Map(frame.placed.map(tile => [tile.id, tile]));
  const components = connectedFeatures(frame.placed);
  const meeples = frame.meeples.map(piece => {
    const tile = tiles.get(piece.tileId);
    if (!tile) return piece;
    const options = tileFeatures(tile.id, tile.turns).filter(feature =>
      (feature.kind === "field") === (piece.kind === "field"));
    const located = piece.featureId ?? featureAt(tile.id, tile.turns, piece.spotU, piece.spotV, piece.kind)
      ?? featureAt(tile.id, tile.turns, piece.u, piece.v, piece.kind);
    if (options.some(feature => feature.id === located)) return { ...piece, featureId: located };
    const connected = options.map(feature => components?.get(segmentKey(tile.x, tile.y, feature.id)));
    const single = options.length === 1 || connected[0] && connected.every(feature => feature === connected[0]);
    return { ...piece, featureId: single ? options[0].id : null };
  });
  const original = frame.meepleOptions;
  const meepleOptions = original && {
    ...original,
    spots: original.spots.map(spot => {
      const tile = tiles.get(spot.tileId);
      return tile ? { ...spot, featureId: spot.featureId ?? featureAt(tile.id, tile.turns, spot.u, spot.v) } : spot;
    })
  };
  return { ...frame, meeples, meepleOptions };
}

function frameKey(frame) {
  const { move, phase, pile, players, placed, meeples, tileOptions, meepleOptions, drawnTile, activePlayer, log } = frame;
  return JSON.stringify([move, phase, pile, players, placed, activePlayer, log,
    meeples.map(({ id, playerId, tileId, kind }) => [id, playerId, tileId, kind]),
    tileOptions?.candidates, tileOptions?.displayedTurns, meepleOptions?.spots.map(spot => spot.id),
    meepleOptions?.pass, drawnTile]);
}

export async function recordReplay(io, initial, signal, onFrame) {
  let packet = initial;
  let previous = null;
  let lastChange = io.now();
  let pendingAdvance = null;
  let sawEndScoring = false;
  while (!signal.aborted) {
    const { frame, navigation } = packet;
    if (frame.tableId !== initial.frame.tableId) throw new Error("The replay table changed.");
    if (!frame.supported) throw new Error("The replay left the supported two-player base-game rules.");
    if (previous && frame.move < previous.move) throw new Error("The replay moved backwards.");
    if (previous && frame.move > previous.move + 1) {
      throw new Error("The replay skipped moves " + (previous.move + 1) + " to " + (frame.move - 1) + ".");
    }

    const key = frameKey(frame);
    if (previous?.key !== key) {
      onFrame(resolveFeatures(frame), navigation.next);
      previous = { key, move: frame.move };
      lastChange = io.now();
      if (pendingAdvance && frame.move > pendingAdvance.move) pendingAdvance = null;
    }
    const settled = io.now() - lastChange >= 700;
    const finishedPhase = frame.phase === "final" || frame.phase === "scoring";
    const end = frame.pile === 0 && frame.players.every(player => player.count === 0 || finishedPhase && player.count === null);
    if (end && frame.phase === "scoring") sawEndScoring = true;
    if (end && frame.phase !== "scoring" && io.now() - lastChange >= 3500 &&
        (frame.phase === "final" || sawEndScoring && (navigation.next === "disabled" || frame.progress === 100))) {
      return "complete";
    }
    if (end && frame.phase === "scoring" && frame.progress === 100 &&
        frame.meeples.every(piece => piece.kind === "field") &&
        frame.players.every(player => Number.isInteger(player.score)) && io.now() - lastChange >= 30000) {
      return "complete";
    }
    if (end && frame.phase === "scoring" && frame.progress === 100 &&
        frame.meeples.every(piece => piece.kind === "field") &&
        frame.players.every(player => Number.isInteger(player.score)) && io.now() - lastChange >= 30000) {
      return "complete";
    }
    if (end && io.now() - lastChange >= 30000) return "incomplete";
    if (settled && pendingAdvance === null && navigation.next === "ready" &&
        frame.phase !== "scoring" && frame.phase !== "final") {
      if (await io.next(navigation, frame)) pendingAdvance = { move: frame.move, started: io.now() };
    }
    if (pendingAdvance && io.now() - pendingAdvance.started > 8000) {
      throw new Error("The replay did not advance after pressing Next.");
    }
    await io.wait();
    if (!signal.aborted) packet = await io.read();
  }
  return "stopped";
}
