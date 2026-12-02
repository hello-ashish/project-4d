import { describe, expect, it } from "vitest";
import { project4D, rotate4D, rotateAll } from "../src/engine/math4d";
import { combineFrameChunks, createFramePointChunk } from "../src/engine/videoFrames";
import { decodeDepthPointCloud } from "../src/engine/depthBackend";

describe("4D rotations", () => {
  it("leaves coordinates unchanged at zero angle", () => {
    expect(rotate4D([1, 2, 3, 4], "XW", 0)).toEqual([1, 2, 3, 4]);
  });

  describe("video frame to 4D points", () => {
    it("uses the frame timestamp as W and preserves source RGB with a flat Z", () => {
      const chunk = createFramePointChunk(
        new Uint8ClampedArray([10, 20, 30, 255, 40, 50, 60, 255]),
        2,
        1,
        2,
        2.5,
        5
      );

      expect(Array.from(chunk.coordinates)).toEqual([-2, 1, 0, 0, 2, 1, 0, 0]);
      expect(Array.from(chunk.colors)).toEqual([10, 20, 30, 40, 50, 60]);
    });

    describe("depth backend binary contract", () => {
      it("decodes 4D coordinates, RGB, frame index, and source timestamp", () => {
        const header = new TextEncoder().encode(JSON.stringify({
          schemaVersion: 1,
          frameCount: 1,
          pointCount: 1,
          sampleWidth: 1,
          sampleHeight: 1,
          sourceWidth: 1,
          sourceHeight: 1,
          duration: 1,
          depthEnabled: true,
          depthModel: "depth-anything/Depth-Anything-V2-Small-hf",
          relativeDepth: true,
          extractionMode: "opencv-source-frames",
        }));
        const padding = (4 - ((4 + header.length) % 4)) % 4;
        const buffer = new ArrayBuffer(4 + header.length + padding + 16 + 4 + 4 + 4);
        const bytes = new Uint8Array(buffer);
        new DataView(buffer).setUint32(0, header.length, true);
        bytes.set(header, 4);
        let offset = 4 + header.length + padding;
        new Float32Array(buffer, offset, 4).set([1, 2, 3, 0.5]);
        offset += 16;
        bytes.set([10, 20, 30], offset);
        offset = (offset + 3 + 3) & ~3;
        new Uint32Array(buffer, offset, 1).set([7]);
        offset += 4;
        new Float32Array(buffer, offset, 1).set([0.75]);

        const cloud = decodeDepthPointCloud(buffer);
        expect(Array.from(cloud.coordinates)).toEqual([1, 2, 3, 0.5]);
        expect(Array.from(cloud.colors)).toEqual([10, 20, 30]);
        expect(Array.from(cloud.frameIndices)).toEqual([7]);
        expect(Array.from(cloud.frameTimes)).toEqual([0.75]);
        expect(cloud.depthEnabled).toBe(true);
      });
    });

    it("keeps every extracted frame and its timestamp in the combined dataset", () => {
      const pixels = new Uint8ClampedArray([1, 2, 3, 255]);
      const chunks = [
        createFramePointChunk(pixels, 1, 1, 1, 0, 1),
        createFramePointChunk(pixels, 1, 1, 1, 1, 1),
      ];
      const cloud = combineFrameChunks(chunks, 1, 1, 16, 16, 1, "video-frame-callback");

      expect(cloud.frameCount).toBe(2);
      expect(cloud.pointCount).toBe(2);
      expect(Array.from(cloud.frameTimes)).toEqual([0, 1]);
      expect(Array.from(cloud.coordinates.filter((_, index) => index % 4 === 3))).toEqual([-1, 1]);
    });
  });

  it("rotates XW by 90 degrees", () => {
    expect(rotate4D([1, 0, 0, 0], "XW", Math.PI / 2).map((v) => Math.round(v))).toEqual([0, 0, 0, 1]);
  });

  it("preserves Euclidean distance", () => {
    const p = [1.2, -0.4, 2.1, 0.7] as const;
    const q = rotateAll(p, { XY: 0.31, XZ: -0.2, XW: 0.7, YZ: 0.4, YW: -0.5, ZW: 0.25 });
    const norm = (v: readonly number[]) => v.reduce((sum, n) => sum + n * n, 0);
    expect(Math.abs(norm(q) - norm(p))).toBeLessThan(1e-10);
  });

  it("inverse rotation restores the point", () => {
    const p = [0.3, -1.1, 2.2, 0.8] as const;
    const q = rotate4D(p, "ZW", 0.73);
    const r = rotate4D(q, "ZW", -0.73);
    r.forEach((n, i) => expect(n).toBeCloseTo(p[i], 12));
  });
});

describe("4D projection", () => {
  it("uses orthographic projection without scale", () => {
    expect(project4D([2, 3, 4, 5], "orthographic", 3, 0)).toEqual([2, 3, 4]);
  });

  it("handles the projection singularity safely", () => {
    expect(project4D([1, 1, 1, 3.2], "perspective", 0.1, 0)[0]).toBeGreaterThan(0);
  });
});
