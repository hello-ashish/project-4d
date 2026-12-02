export type Vector4 = readonly [number, number, number, number];
export type Plane4D = "XY" | "XZ" | "XW" | "YZ" | "YW" | "ZW";

export function rotate4D(p: Vector4, plane: Plane4D, angle: number): Vector4 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const [x, y, z, w] = p;
  let a = x, b = y;
  if (plane === "XY") [a, b] = [x * c - y * s, x * s + y * c];
  if (plane === "XZ") [a, b] = [x * c - z * s, x * s + z * c];
  if (plane === "XW") [a, b] = [x * c - w * s, x * s + w * c];
  if (plane === "YZ") [a, b] = [y * c - z * s, y * s + z * c];
  if (plane === "YW") [a, b] = [y * c - w * s, y * s + w * c];
  if (plane === "ZW") [a, b] = [z * c - w * s, z * s + w * c];
  if (plane === "XY") return [a, b, z, w];
  if (plane === "XZ") return [a, y, b, w];
  if (plane === "XW") return [a, y, z, b];
  if (plane === "YZ") return [x, a, b, w];
  if (plane === "YW") return [x, a, z, b];
  return [x, y, a, b];
}

export function rotateAll(p: Vector4, angles: Record<Plane4D, number>): Vector4 {
  let q = p;
  (["XY", "XZ", "XW", "YZ", "YW", "ZW"] as Plane4D[]).forEach((plane) => {
    q = rotate4D(q, plane, angles[plane]);
  });
  return q;
}

export function project4D(
  p: Vector4,
  mode: "perspective" | "orthographic",
  distance = 3,
  wPosition = 0
): [number, number, number] {
  const [x, y, z, w] = p;
  const delta = w - wPosition;
  if (mode === "orthographic") return [x, y, z];
  const denom = Math.max(distance - delta, 0.1);
  const scale = distance / denom;
  return [x * scale, y * scale, z * scale];
}

export function tesseractVertices(): Vector4[] {
  const vertices: Vector4[] = [];
  for (let i = 0; i < 16; i++) {
    vertices.push([
      i & 1 ? 1 : -1,
      i & 2 ? 1 : -1,
      i & 4 ? 1 : -1,
      i & 8 ? 1 : -1,
    ]);
  }
  return vertices;
}

export function tesseractEdges(): [number, number][] {
  const edges: [number, number][] = [];
  for (let i = 0; i < 16; i++) {
    for (let bit = 1; bit < 16; bit <<= 1) {
      const j = i ^ bit;
      if (i < j) edges.push([i, j]);
    }
  }
  return edges;
}
