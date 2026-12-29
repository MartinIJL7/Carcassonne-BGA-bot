const delay = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));

export function connectReplay(chrome, tabId) {
  let frameIds;
  let injectionError;

  async function send(frameId, message) {
    try {
      return await chrome.tabs.sendMessage(tabId, message, { frameId });
    } catch {
      return undefined;
    }
  }

  async function discover() {
    const target = { tabId, allFrames: true };
    const files = ["capture.js"];
    try {
      const results = await chrome.scripting.executeScript({ target, files });
      frameIds = [...new Set([0, ...results.map(({ frameId }) => frameId)])];
      injectionError = null;
    } catch (error) {
      frameIds = [0];
      try {
        await chrome.scripting.executeScript({ target: { tabId }, files });
        injectionError = null;
      } catch {
        injectionError = error.message;
      }
    }
  }

  async function read() {
    if (!frameIds) await discover();
    let responses = [];
    for (let attempt = 0; attempt < 8; attempt++) {
      responses = (await Promise.all(frameIds.map(async frameId => ({
        frameId, probe: await send(frameId, { type: "recorder-probe" })
      })))).filter(({ probe }) => probe);
      const navigators = responses.filter(({ probe }) => probe.navigation);
      const chosen = navigators.find(({ probe }) => probe.navigation.next === "ready") ?? navigators[0];
      if (chosen) {
        const navigation = { ...chosen.probe.navigation, frameId: chosen.frameId };
        const frame = responses.map(({ probe }) => probe.frame).find(frame =>
          frame && (!navigation.tableId || !frame.tableId || frame.tableId === navigation.tableId));
        if (frame) {
          const tableId = frame.tableId ?? navigation.tableId;
          if (!tableId) throw new Error("The board and replay toolbar were found, but BGA’s table number could not be read.");
          const move = navigation.move ?? frame.move;
          if (!Number.isInteger(move)) throw new Error("The replay toolbar was found, but its move number could not be read.");
          return { frame: { ...frame, tableId, move, progress: navigation.progress ?? frame.progress }, navigation };
        }
      }
      if (attempt === 2) await discover();
      await delay(150);
    }
    if (!responses.length) {
      throw new Error(injectionError
        ? "Chrome did not grant access to this tab. Open the recorder on the BGA replay tab and check its site access."
        : "Chrome did not connect the recorder to the replay tab. Reload the tab and reopen the side panel.");
    }
    const captureError = responses.find(({ probe }) => probe.error)?.probe.error;
    if (captureError) throw new Error("The recorder could not read the replay: " + captureError);
    if (responses.some(({ probe }) => probe.frame)) {
      throw new Error("The Carcassonne board was found, but the replay toolbar or move number was not detected.");
    }
    if (responses.some(({ probe }) => probe.navigation || probe.boardFound)) {
      throw new Error("The replay tab was found, but the Carcassonne tile grid could not be read.");
    }
    throw new Error("This tab does not expose a Carcassonne replay board or replay toolbar.");
  }

  return {
    now: () => performance.now(),
    wait: () => delay(125),
    read,
    async next(navigation, frame) {
      const result = await send(navigation.frameId, {
        type: "recorder-next", reader: navigation.reader, move: navigation.move, tableId: frame.tableId
      });
      if (result?.error) throw new Error(result.error);
      return result === true;
    }
  };
}
