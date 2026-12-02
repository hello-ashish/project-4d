import type { VideoPointCloud } from "../types/scene";

interface DepthPointCloudHeader {
  schemaVersion: number;
  frameCount: number;
  pointCount: number;
  sampleWidth: number;
  sampleHeight: number;
  sourceWidth: number;
  sourceHeight: number;
  duration: number;
  depthEnabled: boolean;
  depthModel: string;
  relativeDepth: boolean;
  extractionMode: "opencv-source-frames";
}

function assertRange(offset: number, byteLength: number, total: number): void {
  if (!Number.isSafeInteger(offset) || offset < 0 || offset + byteLength > total) {
    throw new Error("Depth service returned a truncated point-cloud file.");
  }
}

export function decodeDepthPointCloud(buffer: ArrayBuffer): VideoPointCloud {
  if (buffer.byteLength < 4) throw new Error("Depth service returned an invalid point-cloud file.");
  const view = new DataView(buffer);
  const headerLength = view.getUint32(0, true);
  assertRange(4, headerLength, buffer.byteLength);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLength))) as DepthPointCloudHeader;
  if (
    header.schemaVersion !== 1 ||
    !Number.isSafeInteger(header.pointCount) ||
    !Number.isSafeInteger(header.frameCount) ||
    header.pointCount < 1 ||
    header.frameCount < 1
  ) {
    throw new Error("Depth service returned unsupported point-cloud metadata.");
  }

  let offset = (4 + headerLength + 3) & ~3;
  const coordinateLength = header.pointCount * 4 * Float32Array.BYTES_PER_ELEMENT;
  assertRange(offset, coordinateLength, buffer.byteLength);
  const coordinates = new Float32Array(buffer.slice(offset, offset + coordinateLength));
  offset += coordinateLength;

  const colorLength = header.pointCount * 3;
  assertRange(offset, colorLength, buffer.byteLength);
  const colors = new Uint8Array(buffer.slice(offset, offset + colorLength));
  offset = (offset + colorLength + 3) & ~3;

  const indexLength = header.pointCount * Uint32Array.BYTES_PER_ELEMENT;
  assertRange(offset, indexLength, buffer.byteLength);
  const frameIndices = new Uint32Array(buffer.slice(offset, offset + indexLength));
  offset += indexLength;

  const frameTimesLength = header.frameCount * Float32Array.BYTES_PER_ELEMENT;
  assertRange(offset, frameTimesLength, buffer.byteLength);
  const frameTimes = new Float32Array(buffer.slice(offset, offset + frameTimesLength));

  return {
    coordinates,
    colors,
    frameIndices,
    frameTimes,
    frameCount: header.frameCount,
    pointCount: header.pointCount,
    sampleWidth: header.sampleWidth,
    sampleHeight: header.sampleHeight,
    sourceWidth: header.sourceWidth,
    sourceHeight: header.sourceHeight,
    duration: header.duration,
    extractionMode: header.extractionMode,
    depthEnabled: header.depthEnabled,
    depthModel: header.depthModel,
    relativeDepth: header.relativeDepth,
  };
}
