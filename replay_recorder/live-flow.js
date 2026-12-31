const pollMs = 250;
const settleMs = 1500;

const pause = (signal, milliseconds) => new Promise((resolve, reject) => {
  signal.throwIfAborted();
  const stop = () => {
    clearTimeout(timer);
    reject(signal.reason);
  };
  const timer = setTimeout(() => {
    signal.removeEventListener("abort", stop);
    resolve();
  }, milliseconds);
  signal.addEventListener("abort", stop, { once: true });
});

function ready(packet) {
  const { phase, pile, players, activePlayer, ownTurn, viewerId, heldTileId, activeTileId, meepleOptions } = packet.frame;
  if (!Number.isInteger(pile) || players.some(player => ![player.count, player.score, player.reserve].every(Number.isInteger))) return false;
  if (phase === "final") return pile === 0 && players.every(player => player.count === 0);
  if (!activePlayer) return false;
  const viewer = players.find(player => player.id === viewerId);
  if (!viewer || !!heldTileId !== !!viewer.count) return false;
  if (phase === "tile") {
    const active = players.find(player => player.id === activePlayer);
    return active?.count === 1 && (!ownTurn || !!heldTileId && heldTileId === activeTileId);
  }
  return phase === "meeple" && (!ownTurn || !!meepleOptions?.pass && !packet.confirmMeeple);
}

export function startingSeat(frame) {
  if (frame.placed.length === 1 && frame.phase === "tile") return frame.activePlayer;
  if (frame.placed.length === 2 && frame.phase === "meeple") return frame.activePlayer;
  const placed = new Set(frame.placed.filter(point => point.id !== 36).map(point => point.id));
  const events = frame.log.filter(event => event.kind === "tile" && placed.has(event.tile?.id) && event.playerId);
  return placed.size && new Set(events.map(event => event.tile.id)).size === placed.size ? events.at(-1).playerId : null;
}

export function describeMove(move) {
  if (move.kind === "tile") return `Place tile ${move.tileId} at (${move.x}, ${move.y}), ${move.turns.map(turn => turn * 90).join("° or ")}°.`;
  if (move.kind === "meeple") return `Place a meeple on ${move.spotId} (${move.featureId}).`;
  return move.kind === "pass" ? "Pass on the meeple." : "Wait for BGA to replace the unplaceable tile.";
}

export class LiveFlow {
  constructor(io, bridge, signal, report, { now = () => performance.now(), wait = pause } = {}) {
    this.io = io;
    this.bridge = bridge;
    this.signal = signal;
    this.report = report;
    this.now = now;
    this.wait = wait;
  }

  async read() {
    this.signal.throwIfAborted();
    const packet = await this.io.read();
    this.signal.throwIfAborted();
    if (!packet.frame.supported) throw new Error(packet.frame.unsupportedReason ?? "BGA's board does not match the two-player base game.");
    return packet;
  }

  async settled({ accept = ready, timeout = 15_000, minimum = settleMs, observe = () => {} } = {}) {
    const deadline = this.now() + timeout;
    let lastKey;
    let changed = this.now();
    let reads = 0;
    while (this.now() <= deadline) {
      const packet = await this.read();
      observe(packet);
      if (!accept(packet)) {
        lastKey = undefined;
        reads = 0;
      } else {
        if (packet.decisionKey !== lastKey) {
          lastKey = packet.decisionKey;
          changed = this.now();
          reads = 0;
        }
        reads++;
        if (reads >= 2 && this.now() - changed >= minimum) return packet;
      }
      await this.wait(this.signal, pollMs);
    }
    throw new Error("BGA did not reach the expected settled position. Check the table before resuming.");
  }

  async command(before, move, firstPlayerId) {
    const current = await this.read();
    if (!ready(current) || before.decisionKey !== current.decisionKey) {
      throw new Error("BGA changed while the bot was thinking. The suggestion expired.");
    }
    let packet = current;
    const click = async (target, operation, turns) => {
      this.signal.throwIfAborted();
      await this.io.click(target, operation, move, turns);
    };
    const stillOurTile = target => target.frame.phase === "tile" && target.frame.ownTurn &&
      target.positionKey === before.positionKey && target.stage?.id === move.tileId &&
      target.stage.x === move.x && target.stage.y === move.y && Number.isInteger(target.stage.turns);
    if (move.kind === "tile") {
      if (!stillOurTile(packet)) {
        await click(packet, "stage");
        packet = await this.settled({ accept: stillOurTile, timeout: 5000, minimum: pollMs });
      }
      const seen = new Set();
      while (!move.turns.includes(packet.stage.turns)) {
        const turns = packet.stage.turns;
        if (!packet.rotate || seen.has(turns)) throw new Error("BGA did not offer the engine's chosen rotation.");
        seen.add(turns);
        await click(packet, "rotate", turns);
        packet = await this.settled({ accept: next => stillOurTile(next) && next.stage.turns !== turns,
          timeout: 5000, minimum: pollMs });
      }
      await click(packet, "confirmTile");
    } else if (move.kind !== "wait") {
      await click(packet, move.kind);
    }
    this.report(move.kind === "wait" ? "Waiting for BGA to replace the tile…" : "Waiting for BGA to settle…");
    const evidence = this.evidence(before);
    const nextPosition = next => ready(next) && next.positionKey !== before.positionKey;
    const pendingMeeple = next => move.kind === "meeple" && next.frame.ownTurn &&
      next.frame.phase === "meeple" && next.confirmMeeple && next.frame.tableId === before.frame.tableId;
    let after = await this.settled({ accept: next => nextPosition(next) || pendingMeeple(next),
      observe: evidence.observe, timeout: 50_000 });
    if (pendingMeeple(after)) {
      await click(after, "confirmMeeple");
      after = await this.settled({ accept: nextPosition, observe: evidence.observe, timeout: 50_000 });
    }
    const verification = await this.verifyObserved(before, after, firstPlayerId, move.kind === "wait" ? null : move, evidence);
    return { after, verification };
  }

  evidence(before) {
    const spotted = new Map();
    const between = new Map();
    return { spotted, between, observe: packet => {
      for (const piece of packet.frame.meeples) {
        if (piece.featureId) spotted.set(piece.id, piece);
      }
      if (ready(packet) && packet.positionKey !== before.positionKey) {
        between.set(packet.positionKey, packet);
        if (between.size > 12) between.delete(between.keys().next().value);
      }
    } };
  }

  async verify(before, after, firstPlayerId, command = null, spotted = []) {
    return this.bridge("/verify", { before: before.frame, frame: after.frame, firstPlayerId, command, spotted }, this.signal);
  }

  async verifyObserved(before, after, firstPlayerId, command, { spotted, between }) {
    const pieces = [...spotted.values()];
    const allowedAdded = before.frame.phase === "tile" ? 1 : 0;
    if (after.frame.placed.length - before.frame.placed.length > allowedAdded) {
      // An opponent may respond inside the settling window. Intermediate reads are
      // evidence only. Both transitions must verify before another search runs.
      let mismatch;
      for (const middle of between.values()) {
        if (middle.positionKey === after.positionKey || middle.frame.phase !== "tile"
            || middle.frame.placed.length !== before.frame.placed.length + allowedAdded) continue;
        try {
          await this.verify(before, middle, firstPlayerId, command, pieces);
          return await this.verify(middle, after, firstPlayerId, null, pieces);
        } catch (error) {
          this.signal.throwIfAborted();
          mismatch = error;
        }
      }
      if (mismatch) throw mismatch;
    }
    return this.verify(before, after, firstPlayerId, command, pieces);
  }

  async suggest(packet, firstPlayerId) {
    const decisionKey = packet.decisionKey;
    const result = await this.bridge("/decision", { frame: packet.frame, firstPlayerId, decisionKey }, this.signal);
    const latest = await this.read();
    if (result.decisionKey !== decisionKey || latest.decisionKey !== decisionKey || !ready(latest)) {
      throw new Error("BGA changed while the bot was thinking. The suggestion expired.");
    }
    return result.move;
  }

  async waitForOpponent(before, firstPlayerId) {
    this.report("Waiting for the other player…");
    const evidence = this.evidence(before);
    const after = await this.settled({ timeout: Infinity,
      accept: next => ready(next) && next.positionKey !== before.positionKey,
      observe: evidence.observe
    });
    const verification = await this.verifyObserved(before, after, firstPlayerId, null, evidence);
    return { after, verification };
  }
}
