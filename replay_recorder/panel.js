import { recordReplay, tileCatalog } from "./recording.js";
import { connectReplay } from "./connection.js";

const record = document.getElementById("record");
const stop = document.getElementById("stop");
const download = document.getElementById("download");
const status = document.getElementById("status");
const tabParam = new URLSearchParams(location.search).get("tabId");
const tabId = /^\d+$/.test(tabParam ?? "") ? Number(tabParam) : NaN;
let controller;
let recording;

if (!Number.isSafeInteger(tabId)) {
  record.disabled = true;
  status.textContent = "Open the recorder from its toolbar icon on the BGA replay tab.";
}

record.addEventListener("click", async () => {
  if (!Number.isSafeInteger(tabId)) return;
  controller = new AbortController();
  record.disabled = true;
  stop.disabled = false;
  status.textContent = "Reading replay…";
  try {
    const io = connectReplay(chrome, tabId);
    const initial = await io.read();
    const { frame, navigation } = initial;
    if (!frame.supported) throw new Error("This replay does not match the two-player base-game setup.");
    if (frame.placed.length !== 1) throw new Error("The board was found at Move " + frame.move +
      ". Use BGA’s Go back to first move button, then click Record replay again.");
    recording = { version: 1, tableId: frame.tableId, viewerId: navigation.viewerId,
      status: "recording", tileCatalog, frames: [] };
    download.disabled = true;
    recording.status = await recordReplay(io, initial, controller.signal, (snapshot, next) => {
      recording.frames.push(snapshot);
      status.textContent = "Table #" + recording.tableId + " · Move " + snapshot.move + " · " + recording.frames.length + " recorded states."
        + (next === "unavailable" ? " Automatic stepping is unavailable. Use BGA’s single-step forward control." : "");
      download.disabled = false;
    });
    status.textContent = recording.status === "complete" ? "Replay recorded. Download the JSON to verify it."
      : recording.status === "incomplete" && recording.frames.at(-1)?.progress === 100
        ? "Replay reached 100%. Download the JSON to verify the captured scoreboard."
      : recording.status === "incomplete" ? "BGA did not confirm the final score. You can download the captured states."
      : "Recording stopped. You can download the captured states.";
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (recording?.status === "recording") {
      recording.status = "incomplete";
      recording.error = message;
    }
    status.textContent = message;
  } finally {
    stop.disabled = true;
    record.disabled = !Number.isSafeInteger(tabId);
    download.disabled = !recording?.frames.length;
  }
});

stop.addEventListener("click", () => controller?.abort());

download.addEventListener("click", () => {
  if (!recording?.frames.length) return;
  const capture = { ...recording, status: recording.status === "recording" ? "incomplete" : recording.status };
  const url = URL.createObjectURL(new Blob([JSON.stringify(capture)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "carcassonne-replay-" + recording.tableId + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
