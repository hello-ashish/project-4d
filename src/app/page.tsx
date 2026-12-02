"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import {
  Upload, Save, Settings, Maximize2, ChevronDown, Eye, EyeOff,
  Box, Grid3X3, RotateCcw, Play, Pause, Square, SkipBack, SkipForward,
  Plus, Layers3
} from "lucide-react";
import { combineFrameChunks, createFramePointChunk, type FramePointChunk } from "@/engine/videoFrames";
import { decodeDepthPointCloud } from "@/engine/depthBackend";
import type { Plane4D, ProjectionMode, SceneObject, VideoPointCloud, ViewMode } from "@/types/scene";

const Visualizer = dynamic(() => import("@/components/Visualizer"), { ssr: false });

const planes: Plane4D[] = ["XY", "XZ", "XW", "YZ", "YW", "ZW"];
const depthApiUrl = process.env.NEXT_PUBLIC_DEPTH_API_URL ?? "http://localhost:8000";
const processingStages: Record<string, string> = {
  extracting_frames: "Extracting frames",
  loading_depth_model: "Loading depth model",
  estimating_depth: "Estimating depth",
  generating_3d_geometry: "Generating 3D geometry",
  mapping_time_to_w: "Mapping time to W",
  constructing_4d_volume: "Constructing 4D volume",
  rendering_completed_scene: "Rendering completed scene",
};
const videoRotationDefaults: Record<Plane4D, number> = {
  XY: 0, XZ: 0, XW: 0, YZ: 0, YW: 0, ZW: Math.PI / 3,
};

export default function Home() {
  const [angles, setAngles] = useState<Record<Plane4D, number>>({
    XY: 0.12, XZ: 0, XW: 0.28, YZ: 0, YW: 0.18, ZW: 0,
  });
  const [projection, setProjection] = useState<ProjectionMode>("perspective");
  const [object, setObject] = useState<SceneObject>("Tesseract");
  const [viewMode, setViewMode] = useState<ViewMode>("4d");
  const [rightTab, setRightTab] = useState("4D Controls");
  const [playing, setPlaying] = useState(true);
  const [timeline, setTimeline] = useState(38);
  const [wPosition, setWPosition] = useState(0);
  const [projectionWPosition, setProjectionWPosition] = useState(0);
  const [projectionDistance, setProjectionDistance] = useState(3);
  const [pointSize, setPointSize] = useState(2);
  const [sliceEnabled, setSliceEnabled] = useState(false);
  const [sliceThickness, setSliceThickness] = useState(0.08);
  const [depthEnabled, setDepthEnabled] = useState(true);
  const [depthIntensity, setDepthIntensity] = useState(1);
  const [nearDepth, setNearDepth] = useState(1.5);
  const [farDepth, setFarDepth] = useState(-1.5);
  const [invertDepth, setInvertDepth] = useState(false);
  const [depthQuality, setDepthQuality] = useState("balanced");
  const [pointDensity, setPointDensity] = useState("medium");
  const [surfaceEnabled, setSurfaceEnabled] = useState(false);
  const [depthServiceStatus, setDepthServiceStatus] = useState("Checking depth service");
  const [processingStage, setProcessingStage] = useState("extracting_frames");
  const [fileName, setFileName] = useState("UNTITLEd-4D-SCENE");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoMeta, setVideoMeta] = useState("No media loaded");
  const [videoDuration, setVideoDuration] = useState(0);
  const [pointCloud, setPointCloud] = useState<VideoPointCloud | null>(null);
  const [processingError, setProcessingError] = useState("");
  const [processing, setProcessing] = useState(false);
  const [processingProgress, setProcessingProgress] = useState(0);
  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const processingVideoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    setWPosition((timeline / 50) - 1);
  }, [timeline]);

  useEffect(() => () => {
    if (videoUrl) URL.revokeObjectURL(videoUrl);
  }, [videoUrl]);

  useEffect(() => {
    let active = true;
    fetch(`${depthApiUrl}/health`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`Depth service returned HTTP ${response.status}`);
        return response.json() as Promise<{ modelLoaded: boolean; dependenciesAvailable: boolean; modelId: string | null; device: string }>;
      })
      .then((health) => {
        if (!active) return;
        if (!health.dependenciesAvailable) setDepthServiceStatus("Install backend requirements to enable the model");
        else if (health.modelLoaded) setDepthServiceStatus(`Model loaded · ${health.device}`);
        else setDepthServiceStatus("Depth Anything V2 Small · weights download on first run");
      })
      .catch(() => {
        if (active) setDepthServiceStatus("Offline · start the FastAPI depth service");
      });
    return () => { active = false; };
  }, []);

  function handleFile(file?: File) {
    if (!file) return;
    if (!/\.(mp4|webm|mov)$/i.test(file.name)) {
      setVideoMeta("Unsupported format — use MP4, WebM, or MOV");
      return;
    }
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    const url = URL.createObjectURL(file);
    setVideoUrl(url);
    setVideoFile(file);
    setFileName(file.name);
    setPointCloud(null);
    setProcessingError("");
    setProcessingProgress(0);
    setVideoDuration(0);
    setAngles({ ...videoRotationDefaults });
    setViewMode("video");
    setTimeline(0);
    setPlaying(false);
    setVideoMeta(`${(file.size / 1048576).toFixed(1)} MB · Preparing metadata`);
  }

  async function processVideo() {
    if (!videoUrl) {
      fileRef.current?.click();
      return;
    }
    const video = processingVideoRef.current;
    if (!video) return;
    setProcessing(true);
    setProcessingError("");
    setProcessingProgress(0);
    setProcessingStage("extracting_frames");
    setPlaying(false);
    videoRef.current?.pause();

    try {
      if (depthEnabled) {
        if (!videoFile) throw new Error("Select the video again before starting depth reconstruction.");
        await processWithDepthModel(videoFile);
        return;
      }

      if (video.readyState < HTMLMediaElement.HAVE_METADATA) {
        await new Promise<void>((resolve, reject) => {
          const onLoaded = () => { cleanup(); resolve(); };
          const onError = () => { cleanup(); reject(new Error("The browser could not decode this video. Try another supported MP4, WebM, or MOV file.")); };
          const cleanup = () => {
            video.removeEventListener("loadedmetadata", onLoaded);
            video.removeEventListener("error", onError);
          };
          video.addEventListener("loadedmetadata", onLoaded, { once: true });
          video.addEventListener("error", onError, { once: true });
        });
      }
      if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
        await new Promise<void>((resolve, reject) => {
          const onLoaded = () => { cleanup(); resolve(); };
          const onError = () => { cleanup(); reject(new Error("The browser could not decode a video frame.")); };
          const cleanup = () => {
            video.removeEventListener("loadeddata", onLoaded);
            video.removeEventListener("error", onError);
          };
          video.addEventListener("loadeddata", onLoaded, { once: true });
          video.addEventListener("error", onError, { once: true });
        });
      }

      const duration = video.duration;
      if (!Number.isFinite(duration) || duration <= 0) {
        throw new Error("The video has no readable duration.");
      }
      setVideoDuration(duration);
      if (Math.abs(video.currentTime) > 0.001) {
        await new Promise<void>((resolve, reject) => {
          const onSeeked = () => { cleanup(); resolve(); };
          const onError = () => { cleanup(); reject(new Error("Could not rewind the video before frame extraction.")); };
          const cleanup = () => {
            video.removeEventListener("seeked", onSeeked);
            video.removeEventListener("error", onError);
          };
          video.addEventListener("seeked", onSeeked, { once: true });
          video.addEventListener("error", onError, { once: true });
          video.currentTime = 0;
        });
      }

      const sourceAspect = video.videoWidth / video.videoHeight;
      if (!Number.isFinite(sourceAspect) || sourceAspect <= 0) {
        throw new Error("The browser could not read the video's dimensions.");
      }
      const estimatedFrames = Math.ceil(duration * 60);
      const pointBudgetPerFrame = Math.min(48 * 32, Math.max(64, Math.floor(2_000_000 / estimatedFrames)));
      const baseWidth = sourceAspect >= 1 ? 48 : Math.max(2, Math.round(48 * sourceAspect));
      const baseHeight = sourceAspect >= 1 ? Math.max(2, Math.round(48 / sourceAspect)) : 48;
      const densityScale = Math.min(1, Math.sqrt(pointBudgetPerFrame / (baseWidth * baseHeight)));
      const sampleWidth = Math.max(2, Math.round(baseWidth * densityScale));
      const sampleHeight = Math.max(2, Math.round(baseHeight * densityScale));
      const canvas = document.createElement("canvas");
      canvas.width = sampleWidth;
      canvas.height = sampleHeight;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      if (!context) throw new Error("This browser could not create a canvas for video processing.");

      const chunks: FramePointChunk[] = [];
      let lastProgressAt = 0;
      const captureFrame = (timestamp: number) => {
        context.drawImage(video, 0, 0, sampleWidth, sampleHeight);
        const rgba = context.getImageData(0, 0, sampleWidth, sampleHeight).data;
        chunks.push(createFramePointChunk(rgba, sampleWidth, sampleHeight, sourceAspect, timestamp, duration));
      };
      const updateProgress = (timestamp: number) => {
        const now = performance.now();
        if (now - lastProgressAt >= 100) {
          setProcessingProgress(Math.min(99, Math.round((timestamp / duration) * 100)));
          lastProgressAt = now;
        }
      };

      type FrameMetadata = { mediaTime: number };
      type VideoWithFrameCallbacks = HTMLVideoElement & {
        requestVideoFrameCallback?: (callback: (now: number, metadata: FrameMetadata) => void) => number;
        cancelVideoFrameCallback?: (handle: number) => void;
      };
      const frameVideo = video as VideoWithFrameCallbacks;
      let extractionMode: VideoPointCloud["extractionMode"];
      if (frameVideo.requestVideoFrameCallback) {
        extractionMode = "video-frame-callback";
        await new Promise<void>((resolve, reject) => {
          let callbackId: number | undefined;
          let lastMediaTime = -1;
          let finished = false;
          const cleanup = () => {
            video.removeEventListener("ended", onEnded);
            video.removeEventListener("error", onError);
            if (callbackId !== undefined) frameVideo.cancelVideoFrameCallback?.(callbackId);
            video.pause();
          };
          const finish = (error?: Error) => {
            if (finished) return;
            finished = true;
            cleanup();
            if (error) reject(error);
            else resolve();
          };
          const onEnded = () => finish();
          const onError = () => finish(new Error("The browser stopped decoding frames before extraction finished."));
          const onFrame = (_now: number, metadata: FrameMetadata) => {
            if (finished) return;
            try {
              if (metadata.mediaTime > lastMediaTime + 0.00001) {
                const timestamp = Math.min(duration, metadata.mediaTime);
                captureFrame(timestamp);
                lastMediaTime = timestamp;
                updateProgress(timestamp);
              }
            } catch (error) {
              finish(error instanceof Error ? error : new Error("Could not read the decoded video frame."));
              return;
            }
            callbackId = frameVideo.requestVideoFrameCallback?.(onFrame);
          };
          video.addEventListener("ended", onEnded, { once: true });
          video.addEventListener("error", onError, { once: true });
          callbackId = frameVideo.requestVideoFrameCallback?.(onFrame);
          video.play().catch(() => finish(new Error("The browser could not play the video for frame extraction.")));
        });
      } else {
        extractionMode = "30-fps-fallback";
        const fallbackFrameCount = Math.ceil(duration * 30);
        for (let frameIndex = 0; frameIndex < fallbackFrameCount; frameIndex++) {
          const timestamp = Math.min(frameIndex / 30, Math.max(0, duration - 0.001));
          if (Math.abs(video.currentTime - timestamp) > 0.001) {
            await new Promise<void>((resolve, reject) => {
              const onSeeked = () => { cleanup(); resolve(); };
              const onError = () => { cleanup(); reject(new Error("A video frame could not be decoded.")); };
              const cleanup = () => {
                video.removeEventListener("seeked", onSeeked);
                video.removeEventListener("error", onError);
              };
              video.addEventListener("seeked", onSeeked, { once: true });
              video.addEventListener("error", onError, { once: true });
              video.currentTime = timestamp;
            });
          }
          captureFrame(timestamp);
          updateProgress(timestamp);
        }
      }
      if (chunks.length === 0) throw new Error("No video frames were decoded.");
      const cloud = combineFrameChunks(chunks, sampleWidth, sampleHeight, video.videoWidth, video.videoHeight, duration, extractionMode);
      setPointCloud(cloud);
      setProcessingProgress(100);
      setVideoMeta(`${duration.toFixed(1)} sec · ${cloud.frameCount.toLocaleString()} frames · no AI depth · time mapped to W`);
      setTimeline(0);
      if (videoRef.current) videoRef.current.currentTime = 0;
      setViewMode("4d");
    } catch (error) {
      setProcessingError(error instanceof Error ? error.message : "Video processing failed.");
    } finally {
      setProcessing(false);
    }

    async function processWithDepthModel(file: File) {
      const formData = new FormData();
      formData.append("video", file, file.name);
      formData.append("quality", depthQuality);
      formData.append("point_density", pointDensity);
      formData.append("depth_intensity", String(depthIntensity));
      formData.append("near_depth", String(nearDepth));
      formData.append("far_depth", String(farDepth));
      formData.append("invert_depth", String(invertDepth));

      let startResponse: Response;
      try {
        startResponse = await fetch(`${depthApiUrl}/api/process`, { method: "POST", body: formData });
      } catch {
        throw new Error(`Cannot reach the depth service at ${depthApiUrl}. Start it with the backend instructions in README.`);
      }
      if (!startResponse.ok) {
        const error = await startResponse.json().catch(() => null) as { detail?: string } | null;
        throw new Error(error?.detail ?? `Could not start depth processing (HTTP ${startResponse.status}).`);
      }
      const { jobId } = await startResponse.json() as { jobId: string };
      let job: { status: string; stage: string; progress: number; error: string | null };
      do {
        await new Promise((resolve) => window.setTimeout(resolve, 500));
        const statusResponse = await fetch(`${depthApiUrl}/api/process/${jobId}`);
        if (!statusResponse.ok) throw new Error(`Could not read processing status (HTTP ${statusResponse.status}).`);
        job = await statusResponse.json() as typeof job;
        setProcessingStage(job.stage);
        setProcessingProgress(job.progress);
        if (job.status === "failed") throw new Error(job.error ?? "Depth reconstruction failed.");
      } while (job.status !== "completed");

      const resultResponse = await fetch(`${depthApiUrl}/api/process/${jobId}/result`);
      if (!resultResponse.ok) throw new Error(`Could not retrieve the reconstructed point cloud (HTTP ${resultResponse.status}).`);
      const cloud = decodeDepthPointCloud(await resultResponse.arrayBuffer());
      if (!cloud.depthEnabled || !cloud.depthModel) throw new Error("Depth service returned a cloud without estimated depth.");
      setPointCloud(cloud);
      setVideoDuration(cloud.duration);
      setProcessingProgress(100);
      setProcessingStage("rendering_completed_scene");
      setVideoMeta(
        `${cloud.duration.toFixed(1)} sec · ${cloud.frameCount.toLocaleString()} frames · ${cloud.pointCount.toLocaleString()} points · estimated relative depth`
      );
      setTimeline(0);
      if (videoRef.current) videoRef.current.currentTime = 0;
      setViewMode("4d");
    }
  }

  function togglePlayback() {
    const video = videoRef.current;
    if (!video) {
      setPlaying((current) => !current);
      return;
    }
    if (video.paused) {
      void video.play().then(() => setPlaying(true)).catch(() => {
        setPlaying(false);
        setProcessingError("Playback was blocked by the browser. Use the video controls to start playback.");
      });
    } else {
      video.pause();
      setPlaying(false);
    }
  }

  function seekVideo(progress: number) {
    setTimeline(progress);
    const video = videoRef.current;
    if (video && Number.isFinite(video.duration)) {
      video.currentTime = (progress / 100) * video.duration;
    }
  }

  function setTimePosition(position: number) {
    const progress = ((position + 1) / 2) * 100;
    seekVideo(progress);
  }

  function stepVideoFrame(direction: -1 | 1) {
    const video = videoRef.current;
    if (!video) return;
    video.pause();
    setPlaying(false);
    video.currentTime = Math.max(0, Math.min(video.duration || 0, video.currentTime + direction / 30));
  }

  function exportScene() {
    const payload = {
      name: fileName,
      format: "FOURTH 4D scene",
      projection,
      rotations: angles,
      wPosition,
      projectionWPosition,
      projectionDistance,
      depthReconstruction: pointCloud?.depthEnabled
        ? { model: pointCloud.depthModel, type: "estimated relative depth; not metric" }
        : "No AI depth map is present in this scene.",
      frameCount: pointCloud?.frameCount ?? 0,
      pointCount: pointCloud?.pointCount ?? 0,
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `${fileName.replace(/\.[^/.]+$/, "") || "fourth-scene"}-scene.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  function reset4D() {
    setAngles(videoUrl ? { ...videoRotationDefaults } : { XY: 0, XZ: 0, XW: 0, YZ: 0, YW: 0, ZW: 0 });
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><span /></div>
          <div><strong>FOURTH</strong><small>EXPLORE BEYOND THREE DIMENSIONS</small></div>
        </div>
        <div className="project-name">{fileName}<ChevronDown size={14} /></div>
        <div className="top-actions">
          <button className="upload-button" onClick={() => fileRef.current?.click()}><Upload size={15} /> Upload video</button>
          <button title="Export scene JSON" onClick={exportScene}><Save size={16} /></button>
          <button title="Settings"><Settings size={16} /></button>
          <button title="Fullscreen" onClick={() => document.documentElement.requestFullscreen()}><Maximize2 size={15} /></button>
          <input ref={fileRef} hidden type="file" accept="video/mp4,video/webm,video/quicktime" onChange={(e) => handleFile(e.target.files?.[0])} />
        </div>
      </header>

      <aside className="left-sidebar">
        <div className="panel-heading"><span>SCENE EXPLORER</span><button><Plus size={14} /></button></div>
        <section className="scene-section">
          <div className="section-title"><ChevronDown size={13} /><span>MEDIA</span></div>
          <button className="scene-row" onClick={() => setViewMode("video")}>
            <span className="icon-box cyan"><Grid3X3 size={14} /></span>
            <span><strong>Uploaded video</strong><small>{videoMeta}</small></span>
            {videoUrl ? <Eye size={14} /> : <EyeOff size={14} />}
          </button>
        </section>
        <section className="scene-section">
          <div className="section-title"><ChevronDown size={13} /><span>GENERATED</span></div>
          {["Point cloud", "Depth surface", "Temporal 4D volume"].map((name, i) => (
            <button className={`scene-row ${i === 0 ? "active" : ""}`} key={name} onClick={() => setViewMode(i === 0 ? "pointCloud" : i === 1 ? "depth" : "4d")}>
              <span className="icon-box"><Layers3 size={14} /></span>
              <span><strong>{name}</strong><small>{i === 0 ? pointCloud ? `${pointCloud.pointCount.toLocaleString()} points` : "Convert a video first" : i === 1 ? pointCloud?.depthEnabled ? "Estimated surface geometry" : "Requires a depth model" : pointCloud ? `${pointCloud.frameCount.toLocaleString()} frames · time → W` : "T + W mapping"}</small></span>
              <Eye size={14} />
            </button>
          ))}
        </section>
        <section className="scene-section">
          <div className="section-title"><ChevronDown size={13} /><span>MATHEMATICAL OBJECTS</span></div>
          {(["Tesseract", "16-cell", "Hypersphere"] as SceneObject[]).map((name) => (
            <button className={`scene-row ${object === name ? "active" : ""}`} key={name} onClick={() => setObject(name)}>
              <span className="icon-box violet"><Box size={14} /></span>
              <span><strong>{name}</strong><small>4D regular geometry</small></span>
              <Eye size={14} />
            </button>
          ))}
        </section>
        {videoUrl && (
          <video ref={processingVideoRef} className="processing-video" src={videoUrl} muted playsInline preload="auto" onLoadedMetadata={(e) => setVideoMeta(`${e.currentTarget.duration.toFixed(1)} sec · ${e.currentTarget.videoWidth}×${e.currentTarget.videoHeight}`)} />
        )}
        <button className="process-button" onClick={processVideo} disabled={processing}>{processing ? `${processingStages[processingStage] ?? "Processing"} ${processingProgress}%` : pointCloud ? "Reprocess video" : "Convert to 4D"}</button>
      </aside>

      <section className="viewport-wrap">
        <div className="viewport-toolbar">
          <div className="view-switch">
            {(["video", "pointCloud", "4d"] as ViewMode[]).map((mode) => (
              <button key={mode} className={viewMode === mode ? "active" : ""} onClick={() => setViewMode(mode)}>
                {mode === "video" ? "Original" : mode === "pointCloud" ? "3D reconstruction" : "4D representation"}
              </button>
            ))}
          </div>
        </div>
        {videoUrl && (
          <video
            ref={videoRef}
            className={`viewport-video ${viewMode !== "video" ? "viewport-video-hidden" : ""}`}
            src={videoUrl}
            controls={viewMode === "video"}
            playsInline
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onLoadedMetadata={(e) => setVideoDuration(e.currentTarget.duration)}
            onTimeUpdate={(e) => {
              const { currentTime, duration } = e.currentTarget;
              if (Number.isFinite(duration) && duration > 0) setTimeline((currentTime / duration) * 100);
            }}
          />
        )}
        {(viewMode !== "video" || !videoUrl) && (
          <Visualizer
            angles={angles}
            object={object}
            projection={projection}
            projectionDistance={projectionDistance}
            slicePosition={wPosition}
            projectionWPosition={projectionWPosition}
            pointSize={pointSize}
            sliceEnabled={sliceEnabled}
            sliceThickness={sliceThickness}
            surfaceEnabled={surfaceEnabled}
            viewMode={viewMode === "video" ? "4d" : viewMode}
            videoUrl={videoUrl}
            pointCloud={pointCloud}
          />
        )}
        <div className="axis-readout"><span><b>X</b> 1.000</span><span><b>Y</b> 0.420</span><span><b>Z</b> −0.280</span><span className="w"><b>W</b> {wPosition.toFixed(3)}</span></div>
        {viewMode !== "video" && !pointCloud && (
          <div className="empty-visualization">
            <strong>{videoUrl ? "Video not converted yet" : "4D mathematical scene"}</strong>
            <span>{videoUrl ? "Select “Convert to 4D” to capture every decoded frame and map time to W." : "Choose a mathematical object or upload a video to explore."}</span>
          </div>
        )}
        {pointCloud && viewMode !== "video" && (
          <div className="depth-notice">
            {pointCloud.depthEnabled
              ? `${pointCloud.depthModel?.split("/").pop()} · RELATIVE DEPTH · TIME → W · NOT METRIC SCAN`
              : `${pointCloud.frameCount} FRAMES · RGB PIXELS · Z = 0 · TIME → W`}
          </div>
        )}
        {processingError && <div className="processing-error" role="alert">{processingError}<button onClick={() => setProcessingError("")}>Dismiss</button></div>}
        {processing && <div className="processing-overlay"><div className="progress-ring" style={{ "--progress": `${processingProgress * 3.6}deg` } as React.CSSProperties}><span>{processingProgress}%</span></div><strong>{processingStages[processingStage] ?? "Processing video"}</strong><small>{depthEnabled ? "Depth Anything V2 · estimated relative depth" : "Browser frame capture · Z remains flat"}</small></div>}
      </section>

      <aside className="right-sidebar">
        <div className="properties-tabs">
          {["Transform", "4D Controls", "Projection", "Depth", "Appearance"].map((tab) => (
            <button key={tab} className={rightTab === tab ? "active" : ""} onClick={() => setRightTab(tab)}>{tab}</button>
          ))}
        </div>
        <div className="properties-body">
          {rightTab === "4D Controls" ? (
            <>
              <div className="property-heading"><span>4D ROTATIONS</span><button onClick={reset4D} title="Reset 4D"><RotateCcw size={13} /></button></div>
              {planes.map((plane) => (
                <label className="slider-row" key={plane}>
                  <span>{plane} rotation</span><output>{Math.round(angles[plane] * 180 / Math.PI)}°</output>
                  <input type="range" min="-180" max="180" value={Math.round(angles[plane] * 180 / Math.PI)} onChange={(e) => setAngles((a) => ({ ...a, [plane]: Number(e.target.value) * Math.PI / 180 }))} />
                </label>
              ))}
              <div className="divider" />
              <div className="property-heading"><span>W-AXIS POSITION</span></div>
              <label className="slider-row compact"><span>Frame / W position</span><output>{wPosition.toFixed(2)}</output><input type="range" min="-1" max="1" step="0.01" value={wPosition} onChange={(e) => setTimePosition(Number(e.target.value))} /></label>
              <label className="toggle-row"><span>Show current-frame slice</span><input type="checkbox" checked={sliceEnabled} onChange={(e) => setSliceEnabled(e.target.checked)} /><i /></label>
              {sliceEnabled && <label className="slider-row compact"><span>Slice thickness</span><output>{sliceThickness.toFixed(2)}</output><input type="range" min="0.01" max="0.5" step="0.01" value={sliceThickness} onChange={(e) => setSliceThickness(Number(e.target.value))} /></label>}
            </>
          ) : rightTab === "Projection" ? (
            <>
              <div className="property-heading"><span>4D → 3D PROJECTION</span></div>
              <div className="segmented"><button className={projection === "perspective" ? "active" : ""} onClick={() => setProjection("perspective")}>Perspective</button><button className={projection === "orthographic" ? "active" : ""} onClick={() => setProjection("orthographic")}>Orthographic</button></div>
              <label className="slider-row"><span>Projection distance</span><output>{projectionDistance.toFixed(1)}</output><input type="range" min="1" max="8" step="0.1" value={projectionDistance} onChange={(e) => setProjectionDistance(Number(e.target.value))} /></label>
              <label className="slider-row"><span>Projection W center</span><output>{projectionWPosition.toFixed(2)}</output><input type="range" min="-2" max="2" step="0.05" value={projectionWPosition} onChange={(e) => setProjectionWPosition(Number(e.target.value))} /></label>
            </>
          ) : rightTab === "Depth" ? (
            <>
              <div className="property-heading"><span>DEPTH RECONSTRUCTION</span></div>
              <label className="toggle-row"><span>Enable AI depth estimation</span><input type="checkbox" checked={depthEnabled} onChange={(e) => setDepthEnabled(e.target.checked)} /><i /></label>
              <p className="depth-service-status">{depthServiceStatus}</p>
              <p className="depth-help">Apache-2.0 Depth Anything V2 Small estimates relative depth per frame. Results are not metric measurements or physical scans.</p>
              <label className="slider-row"><span>Depth intensity</span><output>{depthIntensity.toFixed(1)}×</output><input type="range" min="0" max="4" step="0.1" value={depthIntensity} disabled={!depthEnabled} onChange={(e) => setDepthIntensity(Number(e.target.value))} /></label>
              <label className="slider-row"><span>Near depth</span><output>{nearDepth.toFixed(1)}</output><input type="range" min="-5" max="5" step="0.1" value={nearDepth} disabled={!depthEnabled || nearDepth <= farDepth} onChange={(e) => setNearDepth(Math.max(Number(e.target.value), farDepth + 0.1))} /></label>
              <label className="slider-row"><span>Far depth</span><output>{farDepth.toFixed(1)}</output><input type="range" min="-5" max="5" step="0.1" value={farDepth} disabled={!depthEnabled || farDepth >= nearDepth} onChange={(e) => setFarDepth(Math.min(Number(e.target.value), nearDepth - 0.1))} /></label>
              <label className="toggle-row"><span>Invert estimated depth</span><input type="checkbox" checked={invertDepth} disabled={!depthEnabled} onChange={(e) => setInvertDepth(e.target.checked)} /><i /></label>
              <label className="select-row"><span>Depth quality</span><select value={depthQuality} disabled={!depthEnabled} onChange={(e) => setDepthQuality(e.target.value)}><option value="fast">Fast · 364 px</option><option value="balanced">Balanced · 518 px</option><option value="high">High · 700 px</option></select></label>
              <label className="select-row"><span>Point density</span><select value={pointDensity} onChange={(e) => setPointDensity(e.target.value)}><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option></select></label>
              <label className="toggle-row"><span>Surface reconstruction</span><input type="checkbox" checked={surfaceEnabled} disabled={!pointCloud?.depthEnabled} onChange={(e) => {
                setSurfaceEnabled(e.target.checked);
                if (e.target.checked) setViewMode("depth");
                else if (viewMode === "depth") setViewMode("4d");
              }} /><i /></label>
            </>
          ) : rightTab === "Appearance" ? (
            <>
              <div className="property-heading"><span>PARTICLE APPEARANCE</span></div>
              <label className="slider-row"><span>Point size</span><output>{pointSize.toFixed(1)} px</output><input type="range" min="1" max="8" step="0.5" value={pointSize} onChange={(e) => setPointSize(Number(e.target.value))} /></label>
              <label className="toggle-row"><span>Background grid</span><input type="checkbox" defaultChecked /><i /></label>
              <label className="toggle-row"><span>Axis indicators</span><input type="checkbox" defaultChecked /><i /></label>
            </>
          ) : (
            <>
              <div className="property-heading"><span>OBJECT TRANSFORM</span></div>
              {["Position", "Scale"].map((name) => (
                <label className="vector-row" key={name}><span>{name}</span><div><input value="0" readOnly /><input value="0" readOnly /><input value="0" readOnly /></div></label>
              ))}
              <div className="divider" /><button className="reset-button" onClick={reset4D}><RotateCcw size={13} /> Reset transform</button>
            </>
          )}
        </div>
      </aside>

      <footer className="timeline">
        <div className="timeline-controls">
          <button title="Previous frame" onClick={() => stepVideoFrame(-1)}><SkipBack size={14} /></button>
          <button className="play-button" onClick={togglePlayback}>{playing ? <Pause size={14} /> : <Play size={14} />}</button>
          <button title="Stop" onClick={() => { videoRef.current?.pause(); if (videoRef.current) videoRef.current.currentTime = 0; setPlaying(false); setTimeline(0); }}><Square size={13} /></button>
          <button title="Next frame" onClick={() => stepVideoFrame(1)}><SkipForward size={14} /></button>
        </div>
        <div className="timeline-track">
          <div className="time-label"><span>00:00</span><strong>{`${String(Math.floor((timeline / 100) * videoDuration / 60)).padStart(2, "0")}:${String(Math.floor((timeline / 100) * videoDuration % 60)).padStart(2, "0")}`}</strong><span>{`${String(Math.floor(videoDuration / 60)).padStart(2, "0")}:${String(Math.floor(videoDuration % 60)).padStart(2, "0")}`}</span></div>
          <div className="track" onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            seekVideo(((e.clientX - rect.left) / rect.width) * 100);
          }}><div className="track-fill" style={{ width: `${timeline}%` }} /><div className="track-marker" style={{ left: `${timeline}%` }} /></div>
          <div className="frame-marks">{[10,28,46,64,82].map((x) => <i key={x} style={{ left: `${x}%` }} />)}</div>
        </div>
        <div className="timeline-meta"><span>W {wPosition.toFixed(2)}</span><span>{viewMode === "4d" ? "4D" : "3D"} · LIVE</span></div>
      </footer>
    </main>
  );
}
