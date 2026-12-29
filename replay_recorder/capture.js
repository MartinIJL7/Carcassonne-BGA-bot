(() => {
  if (globalThis.carcassonneReplayReaderInstalled) return;
  globalThis.carcassonneReplayReaderInstalled = true;
  const reader = crypto.randomUUID();
  const gameBoard = "#map_container";
  const tileNodes = ".bdtile[id^='tile_']";
  const colors = document.createElement("span").style;
  const classicSpriteRows = [
    [1, 2, 4, 7, 9, 12, 14, 15, 17, 19, 22, 22, 27, 30, 33, 36, 40, 40, 48, 48, 48, 57, 57],
    [61, 62, 66, 68, 69, 72]
  ];

  const shown = element => element?.checkVisibility?.({ checkOpacity: true, checkVisibilityCSS: true })
    ?? !!element?.getClientRects().length;
  const text = element => element?.textContent.trim().replace(/\s+/g, " ") ?? "";
  const readNumber = value => /^\d+$/.test(value) ? Number(value) : null;
  const parts = point => /^place_(-?\d+)x(-?\d+)$/.exec(point?.id ?? "");
  const coordinate = element => {
    const match = parts(element);
    return match ? { x: Number(match[1]), y: Number(match[2]) } : null;
  };
  const replayPage = url => /^\/(?:tablereplay|gamereview)(?:\/|$)|^\/archive\/replay\//i.test(url.pathname)
    || url.searchParams.has("replayFrom");
  const tableId = url => url.searchParams.get("table") ?? /^\/archive\/replay\/(\d+)(?:\/|$)/i.exec(url.pathname)?.[1] ?? null;

  function documents() {
    const accessible = [document];
    for (const page of accessible) {
      for (const frame of page.querySelectorAll("iframe")) {
        const inner = frame.contentDocument;
        if (inner && !accessible.includes(inner)) accessible.push(inner);
      }
    }
    return accessible;
  }

  function moveInfo(page) {
    const marker = page.getElementById("move_nbr");
    const header = text(marker?.parentElement?.parentElement) ||
      text(nextControl(page)?.parentElement?.parentElement);
    const match = /^(?:Move\s*#?\s*)?(\d+)$/i.exec(text(marker)) ?? /\bMove\s*#?\s*(\d+)\b/i.exec(header);
    const progress = /\b(?:Progression|Progress)\s*(\d{1,3})\s*%/i.exec(header);
    const table = /\bTable\s*#?\s*(\d+)/i.exec(header);
    return { move: match ? Number(match[1]) : null, progress: progress ? Number(progress[1]) : null,
      visibleTable: table?.[1] ?? null };
  }

  function nextControl(page) {
    const controls = [...page.querySelectorAll('button[aria-label="Next move"][title="Next move"]')].filter(shown);
    return controls.length === 1 ? controls[0] : null;
  }

  const disabled = element => element.matches(":disabled, [aria-disabled='true'], .disabled")
    || element.closest("[aria-disabled='true'], .disabled") !== null;

  function navigationOf(page) {
    const url = new URL(page.URL);
    const { visibleTable, ...info } = moveInfo(page);
    const control = nextControl(page);
    if ((!control && info.move === null) ||
        (!replayPage(url) && !(control && (visibleTable || info.progress !== null)))) return null;
    return {
      ...info, tableId: tableId(url) ?? visibleTable, viewerId: url.searchParams.get("player"), reader,
      next: control ? (disabled(control) ? "disabled" : "ready") : "unavailable"
    };
  }

  function replayDocument() {
    const candidates = documents().flatMap(page => {
      const navigation = navigationOf(page);
      return navigation ? [{ page, navigation }] : [];
    });
    return candidates.find(({ navigation }) => navigation.next !== "unavailable") ?? candidates[0] ?? null;
  }

  function turnsOf(element) {
    if (!element) return null;
    const transform = getComputedStyle(element).transform;
    if (transform === "none") return 0;
    const matrix = new DOMMatrixReadOnly(transform);
    const turns = Math.atan2(matrix.b, matrix.a) / (Math.PI / 2);
    const snapped = Math.round(turns);
    return Math.abs(turns - snapped) < 0.02 ? (snapped + 4) % 4 : null;
  }

  function artOf(element) {
    if (!shown(element)) return null;
    const match = /^(-?[\d.]+)%\s+(-?[\d.]+)%$/.exec(element.style.backgroundPosition);
    if (!match) return null;
    const classic = element.classList.contains("first_edition");
    const x = Number(match[1]) * (classic ? 22 : 15) / 100;
    const y = Number(match[2]) * (classic ? 3 : 9) / 100;
    const column = Math.round(x);
    const row = Math.round(y);
    if (Math.abs(x - column) > 0.02 || Math.abs(y - row) > 0.02 || column < 0 || row < 0) return null;
    if (classic) return classicSpriteRows[row]?.[column] ? { typeId: classicSpriteRows[row][column] } : null;
    const id = row * 16 + column + 1;
    return column < 16 && id <= 72 ? { id } : null;
  }

  function playersOf(page) {
    return [...page.querySelectorAll("#player_boards [id^='player_name_']")].flatMap(element => {
      const id = /^player_name_(\d+)$/.exec(element.id)?.[1];
      if (!id) return [];
      const label = element.querySelector("a") ?? element;
      const score = readNumber(text(page.getElementById("player_score_" + id)));
      const count = readNumber(text(page.getElementById("hand-count-" + id)));
      return [{ id, score, name: text(label), color: label.style.color || element.style.color, count }];
    });
  }

  function spotPoint(element, tileElement) {
    if (!shown(element) || !tileElement) return { u: null, v: null };
    const box = element.getBoundingClientRect();
    const tile = tileElement.getBoundingClientRect();
    if (!tile.width || !tile.height || !box.width || !box.height) return { u: null, v: null };
    const percent = (point, start, size, offset) => Math.round(1000 * (point + size / 2 - start) / offset) / 10;
    return { u: percent(box.x, tile.x, box.width, tile.width), v: percent(box.y, tile.y, box.height, tile.height) };
  }

  function piecesOf(page, tiles, players) {
    return [...page.querySelectorAll(".partisan.partisanboard")].filter(piece =>
      shown(piece) && !piece.closest("#logs, #replaylogs, #player_boards")).map(piece => {
      const match = /^part_(\d+)_(\d+)$/.exec(piece.id);
      const tileId = match ? Number(match[1]) : Number(piece.closest(tileNodes)?.id.slice(5));
      const entry = tiles.get(tileId);
      const color = [...piece.classList].map(label => /^partisan_([\da-f]{6})$/i.exec(label)?.[1]).find(Boolean);
      colors.color = color ? "#" + color : "";
      const player = players.find(p => p.color === colors.color);
      const kind = piece.classList.contains("fieldpartisan") ? "field" : "standing";
      const featureId = kind === "standing" && [66, 67].includes(tileId) && match?.[2] === "2" ? "r0" : undefined;
      return { id: piece.id, playerId: player?.id ?? null, tileId, x: entry?.point.x ?? null, y: entry?.point.y ?? null,
        kind, ...spotPoint(piece, entry?.element), featureId };
    }).sort((a, b) => a.id.localeCompare(b.id));
  }

  function spotsOf(page, tiles) {
    const spots = [...page.querySelectorAll("[id^='partspot_']")].filter(shown).flatMap(element => {
      const match = /^partspot_(\d+)_(\d+)$/.exec(element.id);
      const entry = match && tiles.get(Number(match[1]));
      if (!entry || disabled(element)) return [];
      return [{ id: element.id, tileId: entry.point.id, x: entry.point.x, y: entry.point.y,
        ...spotPoint(element, entry.element), classes: [...element.classList],
        featureId: [66, 67].includes(entry.point.id) && match[2] === "2" ? "r0" : undefined }];
    });
    const pass = [...page.querySelectorAll("#generalactions a, #generalactions button, #action_pass")]
      .some(element => shown(element) && !disabled(element) && /^pass$/i.test(text(element)));
    return { status: spots.length ? "observed" : "unavailable", pass, spots };
  }

  function squaresOf(board, placed) {
    const occupied = new Set(placed.map(({ x, y }) => x + "," + y));
    const candidates = [...board.querySelectorAll("[id^='place_']")].flatMap(marker => {
      const point = coordinate(marker);
      if (!point || occupied.has(point.x + "," + point.y) || marker.closest("#tile_current, .bdtile[id^='tile_']")) return [];
      const raw = [marker, marker.parentElement].filter(element => element && element !== board);
      const visible = raw.filter(element => shown(element) && !disabled(element));
      const classes = [...new Set(visible.flatMap(element => [...element.classList]))];
      const explicit = classes.includes("place");
      const shaded = visible.some(element => {
        const bounds = element.getBoundingClientRect();
        if (bounds.width < 18 || bounds.height < 18 || Math.abs(bounds.width - bounds.height) > bounds.width * 0.2) return false;
        const value = getComputedStyle(element).backgroundColor;
        const rgba = /^rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)$/.exec(value);
        return rgba && Math.max(...rgba.slice(1, 4).map(Number)) < 110 && Number(rgba[4] ?? 1) >= 0.2;
      });
      const degrees = raw.flatMap(element => {
        const value = element.getAttribute("data-allowed-rotations");
        return /^(?:0|90|180|270)(?:\s*,\s*(?:0|90|180|270))*$/.test(value ?? "")
          ? value.split(",").map(degree => Number(degree) / 90) : [];
      });
      return [{ ...point, classes, allowedTurns: [...new Set(degrees)], evidence: explicit ? "class" : shaded ? "shading" : null }];
    });
    const highlighted = candidates.filter(point => point.evidence).map(({ x, y }) => ({ x, y }));
    return { status: highlighted.length ? "observed" : "unavailable", scope: "any-rotation", highlighted, candidates };
  }

  function relevantLog(page, players) {
    const entries = [...page.querySelectorAll("#logs .log_replayable")].filter(shown);
    const relevant = new Set([...entries.slice(0, 12), ...entries.slice(-12),
      ...entries.filter(entry => /\bdiscards\b|wirft es ab|défausse/i.test(text(entry)))]);
    return [...relevant].flatMap(entry => {
      const message = text(entry);
      const kind = /\bplaces a tile\b/i.test(message) ? "tile" :
        /\b(?:places a meeple|does not place a meeple)\b/i.test(message) ? "meeple" :
        /\bdiscards\b|wirft es ab|défausse/i.test(message) ? "discard" :
        /\b(?:scores|completes)\b/i.test(message) ? "score" : null;
      if (!kind) return [];
      const name = text(entry.querySelector(".playername"));
      const playerId = players.find(player => player.name === name)?.id ?? null;
      const art = entry.querySelector(".tile_art");
      const tile = artOf(art);
      let action = /\bdoes not place\b/i.test(message) ? "pass" : null;
      if (kind === "meeple" && !action) action = /\b(?:field|farm)\b/i.test(message) ? "field" :
        /\bcity\b/i.test(message) ? "city" : /\broad\b/i.test(message) ? "road" : /\bmonastery\b/i.test(message) ? "monastery" : "place";
      return [{ id: entry.id || null, kind, playerId, tile, action }];
    });
  }

  function snapshot(page) {
    const board = page.querySelector(gameBoard);
    if (!board || (!page.querySelector(".bgagame-carcassonne") && !board.querySelector("#tile_36.bdtile"))) return null;
    const tiles = new Map([...board.querySelectorAll(tileNodes)].filter(shown).flatMap(element => {
      const id = Number(element.id.slice(5));
      const pos = coordinate(element.querySelector(":scope > [id^='place_']"));
      if (!id || !pos) return [];
      return [[id, { element, point: { ...pos, id, turns: turnsOf(element.querySelector(":scope > .tile_art")) } }]];
    }));
    const placed = [...tiles.values()].map(({ point }) => point).sort((a, b) => a.id - b.id);
    if (!placed.length || placed.some(point => point.turns === null)) return null;
    const players = playersOf(page);
    const title = text(page.getElementById("pagemaintitletext"));
    const final = !!page.querySelector(".gamestate_gameEnd") || /^(?:end of game|game over|game ended)\b/i.test(title);
    const scoring = [...page.querySelectorAll(".pointscored")].some(shown) ||
      /\b(?:final scoring|end[- ]game scoring|scoring the game)\b/i.test(title);
    const phase = scoring ? "scoring" : final ? "final" : /\b(?:place|play|put)\b.{0,30}\b(?:meeple|partisan|follower)\b/i.test(title)
      ? "meeple" : /\bplace a tile\b/i.test(title) ? "tile" : "other";
    const active = players.find(player => player.name && title.startsWith(player.name + " "))?.id ?? null;
    const log = relevantLog(page, players);
    const hand = artOf(page.getElementById("title_tile")) ?? artOf(page.getElementById("handtile0"));
    const pileText = text(page.getElementById("remainingblock")).match(/\d{1,3}/g);
    const pile = pileText?.length === 1 ? Number(pileText[0]) : null;
    const { move, progress, visibleTable } = moveInfo(page);
    return {
      tableId: tableId(new URL(page.URL)) ?? visibleTable, move, progress, phase, activePlayer: active,
      placed, pile, players: players.map(({ id, score, count }) => ({ id, score, count })),
      drawnTile: hand, meeples: piecesOf(page, tiles, players), log,
      tileOptions: phase === "tile" ? { ...squaresOf(board, placed), displayedTurns: turnsOf(page.getElementById("tile_art_current")) } : null,
      meepleOptions: phase === "meeple" ? spotsOf(page, tiles) : null,
      supported: players.length === 2 && placed.some(tile => tile.id === 36) && placed.every(tile => tile.id <= 72)
        && (pile === null || pile + placed.length <= 72) && players.every(player => player.count === null || player.count <= 1)
    };
  }

  chrome.runtime.onMessage.addListener((message, sender, respond) => {
    if (sender.id !== chrome.runtime.id) return;
    try {
      if (message?.type === "recorder-probe") {
        const pages = documents();
        const navigation = replayDocument()?.navigation ?? null;
        const frame = pages.map(snapshot).find(Boolean) ?? null;
        respond({ navigation, frame, boardFound: pages.some(page => page.querySelector(gameBoard)) });
      } else if (message?.type === "recorder-next" && message.reader === reader) {
        const replay = replayDocument();
        const navigation = replay?.navigation;
        if (!navigation || navigation.next !== "ready" || navigation.move !== message.move ||
            (navigation.tableId && navigation.tableId !== message.tableId)) return respond(false);
        const next = nextControl(replay.page);
        if (!next || disabled(next)) return respond(false);
        next.click();
        respond(true);
      }
    } catch (error) {
      respond({ error: error instanceof Error ? error.message : String(error) });
    }
  });
})();
