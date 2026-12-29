import { tileFeatures } from "./feature-catalog.js";

const steps = [[0, -1], [1, 0], [0, 1], [-1, 0]];
const squareKey = (x, y) => x + "," + y;
export const segmentKey = (x, y, id) => squareKey(x, y) + "/" + id;

function portAcross(kind, port) {
  return kind === "field" ? ((port + 4) % 8) ^ 1 : (port + 2) % 4;
}

export function connectedFeatures(placed) {
  const board = new Map();
  for (const { x, y, id, turns } of placed) {
    const features = tileFeatures(id, turns);
    const key = squareKey(x, y);
    if (!features || !Number.isInteger(x) || !Number.isInteger(y) || board.has(key)) return null;
    const segments = features.map(feature => ({ ...feature, x, y, key: segmentKey(x, y, feature.id) }));
    const ports = new Map(segments.flatMap(segment =>
      segment.ports.map(port => [segment.kind + "/" + port, segment])));
    board.set(key, { segments, ports });
  }

  const bySegment = new Map();
  let component = 0;
  for (const tile of board.values()) {
    for (const start of tile.segments) {
      if (bySegment.has(start.key)) continue;
      component++;
      const stack = [start];
      bySegment.set(start.key, component);
      while (stack.length) {
        const { x, y, kind, ports } = stack.pop();
        for (const port of ports) {
          const [dx, dy] = steps[kind === "field" ? Math.floor(port / 2) : port];
          const neighbor = board.get(squareKey(x + dx, y + dy));
          if (!neighbor) continue;
          const other = neighbor.ports.get(kind + "/" + portAcross(kind, port));
          if (!other) return null;
          if (bySegment.has(other.key)) continue;
          bySegment.set(other.key, component);
          stack.push(other);
        }
      }
    }
  }
  return bySegment;
}
