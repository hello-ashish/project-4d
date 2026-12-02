import type { VideoPointCloud } from "../types/scene";

export interface FramePointChunk {
  coordinates: Float32Array;
  colors: Uint8Array;
  timestamp: number;
}

export function createFramePointChunk(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  aspectRatio: number,
  timestamp: number,
  duration: number
): FramePointChunk {
  const pointCount = width * height;
  const coordinates = new Float32Array(pointCount * 4);
  const colors = new Uint8Array(pointCount * 3);
  const w = duration > 0 ? Math.max(-1, Math.min(1, (timestamp / duration) * 2 - 1)) : 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const pointIndex = y * width + x;
      const pixelIndex = pointIndex * 4;
      const coordinateIndex = pointIndex * 4;
      const colorIndex = pointIndex * 3;
      coordinates[coordinateIndex] = ((x / Math.max(1, width - 1)) - 0.5) * 2 * aspectRatio;
      coordinates[coordinateIndex + 1] = (0.5 - y / Math.max(1, height - 1)) * 2;
      coordinates[coordinateIndex + 2] = 0;
      coordinates[coordinateIndex + 3] = w;
      colors[colorIndex] = rgba[pixelIndex];
      colors[colorIndex + 1] = rgba[pixelIndex + 1];
      colors[colorIndex + 2] = rgba[pixelIndex + 2];
    }
  }

  return { coordinates, colors, timestamp };
}

export function combineFrameChunks(
  chunks: FramePointChunk[],
  sampleWidth: number,
  sampleHeight: number,
  sourceWidth: number,
  sourceHeight: number,
  duration: number,
  extractionMode: VideoPointCloud["extractionMode"]
): VideoPointCloud {
  const pointCount = chunks.length * sampleWidth * sampleHeight;
  const coordinates = new Float32Array(pointCount * 4);
  const colors = new Uint8Array(pointCount * 3);
  const frameIndices = new Uint32Array(pointCount);
  const frameTimes = new Float32Array(chunks.length);
  let coordinateOffset = 0;
  let colorOffset = 0;

  chunks.forEach((chunk, index) => {
    coordinates.set(chunk.coordinates, coordinateOffset);
    colors.set(chunk.colors, colorOffset);
    frameIndices.fill(index, index * sampleWidth * sampleHeight, (index + 1) * sampleWidth * sampleHeight);
    frameTimes[index] = chunk.timestamp;
    coordinateOffset += chunk.coordinates.length;
    colorOffset += chunk.colors.length;
  });

  return {
    coordinates,
    colors,
    frameIndices,
    frameTimes,
    frameCount: chunks.length,
    pointCount,
    sampleWidth,
    sampleHeight,
    sourceWidth,
    sourceHeight,
    duration,
    extractionMode,
    depthEnabled: false,
    depthModel: null,
    relativeDepth: false,
  };
}
