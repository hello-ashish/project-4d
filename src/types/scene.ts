export type ProjectionMode = "perspective" | "orthographic";
export type ViewMode = "video" | "pointCloud" | "depth" | "4d";
export type SceneObject = "Tesseract" | "16-cell" | "Hypersphere";
export type Plane4D = "XY" | "XZ" | "XW" | "YZ" | "YW" | "ZW";

export interface VideoPointCloud {
  coordinates: Float32Array;
  colors: Uint8Array;
  frameIndices: Uint32Array;
  frameTimes: Float32Array;
  frameCount: number;
  pointCount: number;
  sampleWidth: number;
  sampleHeight: number;
  sourceWidth: number;
  sourceHeight: number;
  duration: number;
  extractionMode: "video-frame-callback" | "30-fps-fallback" | "opencv-source-frames";
  depthEnabled: boolean;
  depthModel: string | null;
  relativeDepth: boolean;
}
