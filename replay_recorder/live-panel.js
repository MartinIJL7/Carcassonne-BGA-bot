import { callBridge, connectLive } from "./live-connection.js";
import { describeMove, LiveFlow, startingSeat } from "./live-flow.js";

const controls = Object.fromEntries(["table", "rules", "first-label", "first", "preview", "play", "auto", "stop", "status", "verification"]
  .map(id => [id, document.getElementById(id)]));
const tabParam = new URLSearchParams(location.search).get("tabId");
const tabId = /^\d+$/.test(tabParam ?? "") ? Number(tabParam) : NaN;
const io = connectLive(chrome, tabId);
const report = message => { controls.status.textContent = message; };
let controller;
let table;
let first;
let preview;

function buttons() {
  const ready = !!table && controls.rules.checked && !controller;
  for (const id of ["preview", "play", "auto"]) controls[id].disabled = !ready;
  controls.stop.disabled = !controller;
  controls.rules.disabled = !!controller;
  controls.first.disabled = !!controller || !!first;
}

function showTable(frame) {
  if (table) return;
  table = frame.tableId;
  controls.table.textContent = `Table #${table}`;
  for (const player of frame.players) {
    const option = document.createElement("option");
    option.value = player.id;
    option.textContent = player.name;
    controls.first.append(option);
  }
}

function setStartingSeat(frame) {
  first ??= startingSeat(frame);
  if (first) controls.first.value = first;
  controls["first-label"].hidden = false;
  return first ?? (controls.first.value || null);
}

function showVerification(result, frame) {
  const score = frame.players.map(player => `${player.name} ${result.scores[player.id]}`).join(" · ");
  const winner = frame.players.find(player => player.id === result.winnerId);
  controls.verification.textContent = `${result.message}. ${score}.${winner ? " Engine winner " + winner.name + "." : ""}`;
}

async function run(mode) {
  if (controller || !table || !controls.rules.checked) return;
  controller = new AbortController();
  const { signal } = controller;
  const flow = new LiveFlow(io, callBridge, signal, report);
  buttons();
  report("Reading the settled BGA position…");
  try {
    let packet = await flow.settled();
    const firstPlayerId = setStartingSeat(packet.frame);
    if (!firstPlayerId) {
      report("Select who played the first tile, then try again.");
      return;
    }
    while (true) {
      if (packet.frame.phase === "final") {
        report("BGA game finished.");
        return;
      }
      if (!packet.frame.ownTurn) {
        if (mode !== "auto") {
          report("It is the other player's turn.");
          return;
        }
        const { after, verification } = await flow.waitForOpponent(packet, firstPlayerId);
        showVerification(verification, after.frame);
        packet = after;
        continue;
      }
      report("Checking BGA's options and searching…");
      const move = preview?.key === packet.decisionKey && preview.firstPlayerId === firstPlayerId ?
        preview.move : await flow.suggest(packet, firstPlayerId);
      if (mode === "preview") {
        preview = { key: packet.decisionKey, firstPlayerId, move };
        report(describeMove(move));
        return;
      }
      preview = undefined;
      const { after, verification } = await flow.command(packet, move, firstPlayerId);
      showVerification(verification, after.frame);
      packet = after;
      if (mode === "play") {
        report(packet.frame.phase === "final" ? "BGA game finished." : "One decision verified.");
        return;
      }
    }
  } catch (error) {
    preview = undefined;
    report(signal.aborted ? "Stopped. Check BGA before resuming." : "Paused. " + error.message);
  } finally {
    controller = undefined;
    buttons();
  }
}

for (const mode of ["preview", "play", "auto"]) controls[mode].addEventListener("click", () => void run(mode));
controls.rules.addEventListener("change", buttons);
controls.first.addEventListener("change", () => { preview = undefined; });
controls.stop.addEventListener("click", () => controller?.abort());
window.addEventListener("pagehide", () => controller?.abort());

async function initialize() {
  if (!Number.isSafeInteger(tabId)) {
    report("Open the bot from its toolbar icon on the BGA table.");
    return;
  }
  report("Connecting to the BGA table…");
  try {
    const { frame } = await io.read();
    showTable(frame);
    setStartingSeat(frame);
    report("Preview is ready after you confirm the ruleset.");
  } catch (error) {
    report(error.message);
  }
  buttons();
}

void initialize();
