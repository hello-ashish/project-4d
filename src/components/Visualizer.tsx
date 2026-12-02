"use client";

import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls, Grid } from "@react-three/drei";
import { useEffect, useLayoutEffect, useMemo } from "react";
import * as THREE from "three";
import { Plane4D, project4D, rotateAll, tesseractEdges, tesseractVertices } from "@/engine/math4d";
import type { ProjectionMode, SceneObject, VideoPointCloud, ViewMode } from "@/types/scene";

interface Props {
  angles: Record<Plane4D, number>;
  object: SceneObject;
  projection: ProjectionMode;
  projectionDistance: number;
  projectionWPosition: number;
  slicePosition: number;
  pointSize: number;
  sliceEnabled: boolean;
  sliceThickness: number;
  surfaceEnabled: boolean;
  viewMode: ViewMode;
  videoUrl: string | null;
  pointCloud: VideoPointCloud | null;
}

function Tesseract({ angles, projection, projectionDistance, projectionWPosition, sliceEnabled }: Props) {
  const distance = projectionDistance;
  const edges = tesseractEdges();
  const vertices = tesseractVertices();
  const transformed = useMemo(() => vertices.map((v) => {
    const q = rotateAll(v, angles);
    return project4D(q, projection, distance, projectionWPosition);
  }), [angles, projection, distance, projectionWPosition]);

  return (
    <group>
      {edges.map(([a, b], i) => (
        <Line key={i} points={[new THREE.Vector3(...transformed[a]), new THREE.Vector3(...transformed[b])]} color={i % 4 === 0 ? "#63ddff" : "#6f62ff"} lineWidth={0.7} transparent opacity={0.78} />
      ))}
      {transformed.map((p, i) => (
        <mesh key={i} position={p}>
          <sphereGeometry args={[0.035, 12, 12]} />
          <meshBasicMaterial color={i % 3 === 0 ? "#e7faff" : "#56dcff"} />
        </mesh>
      ))}
      {sliceEnabled && <mesh position={[0, 0, -0.01]} rotation={[0, 0, 0]}><ringGeometry args={[1.18, 1.205, 64]} /><meshBasicMaterial color="#a66cff" transparent opacity={0.45} side={THREE.DoubleSide} /></mesh>}
    </group>
  );
}

const pointVertexShader = `
  attribute vec4 position4D;
  attribute vec3 color;
  uniform float uXY;
  uniform float uXZ;
  uniform float uXW;
  uniform float uYZ;
  uniform float uYW;
  uniform float uZW;
  uniform float uDistance;
  uniform float uProjectionWPosition;
  uniform float uSlicePosition;
  uniform float uPerspective;
  uniform float uPointSize;
  varying vec3 vColor;
  varying float vSliceDistance;

  void rotatePair(inout float a, inout float b, float angle) {
    float oldA = a;
    float oldB = b;
    float c = cos(angle);
    float s = sin(angle);
    a = oldA * c - oldB * s;
    b = oldA * s + oldB * c;
  }

  void main() {
    vec4 p = position4D;
    vSliceDistance = abs(p.w - uSlicePosition);
    rotatePair(p.x, p.y, uXY);
    rotatePair(p.x, p.z, uXZ);
    rotatePair(p.x, p.w, uXW);
    rotatePair(p.y, p.z, uYZ);
    rotatePair(p.y, p.w, uYW);
    rotatePair(p.z, p.w, uZW);
    vec3 projected = p.xyz;
    if (uPerspective > 0.5) {
      float denominator = max(uDistance - (p.w - uProjectionWPosition), 0.1);
      projected *= uDistance / denominator;
    }
    vec4 viewPosition = modelViewMatrix * vec4(projected, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = uPointSize;
    vColor = color;
  }
`;

const pointFragmentShader = `
  uniform float uSliceEnabled;
  uniform float uSliceThickness;
  varying vec3 vColor;
  varying float vSliceDistance;

  void main() {
    if (uSliceEnabled > 0.5 && vSliceDistance > uSliceThickness) discard;
    vec2 point = gl_PointCoord - vec2(0.5);
    if (dot(point, point) > 0.25) discard;
    gl_FragColor = vec4(vColor, 1.0);
  }
`;

const surfaceFragmentShader = `
  uniform float uSliceEnabled;
  uniform float uSliceThickness;
  varying vec3 vColor;
  varying float vSliceDistance;

  void main() {
    if (uSliceEnabled > 0.5 && vSliceDistance > uSliceThickness) discard;
    gl_FragColor = vec4(vColor, 1.0);
  }
`;

function PointCloud({ angles, projection, projectionDistance, projectionWPosition, slicePosition, pointSize, pointCloud, sliceEnabled, sliceThickness, surfaceEnabled, viewMode }: Props) {
  const surface = surfaceEnabled && viewMode === "depth";
  const geometry = useMemo(() => {
    if (!pointCloud) return null;
    const result = new THREE.BufferGeometry();
    const positionAttribute = new THREE.BufferAttribute(pointCloud.coordinates, 4);
    result.setAttribute("position", positionAttribute);
    result.setAttribute("position4D", positionAttribute);
    result.setAttribute("color", new THREE.BufferAttribute(pointCloud.colors, 3, true));
    if (surface) {
      const { frameCount, sampleWidth, sampleHeight } = pointCloud;
      const indices = new Uint32Array(frameCount * (sampleWidth - 1) * (sampleHeight - 1) * 6);
      let offset = 0;
      const pointsPerFrame = sampleWidth * sampleHeight;
      for (let frame = 0; frame < frameCount; frame++) {
        const frameOffset = frame * pointsPerFrame;
        for (let y = 0; y < sampleHeight - 1; y++) {
          for (let x = 0; x < sampleWidth - 1; x++) {
            const topLeft = frameOffset + y * sampleWidth + x;
            const topRight = topLeft + 1;
            const bottomLeft = topLeft + sampleWidth;
            const bottomRight = bottomLeft + 1;
            indices.set([topLeft, bottomLeft, topRight, topRight, bottomLeft, bottomRight], offset);
            offset += 6;
          }
        }
      }
      result.setIndex(new THREE.BufferAttribute(indices, 1));
    }
    return result;
  }, [pointCloud, surface]);

  const material = useMemo(() => new THREE.ShaderMaterial({
    uniforms: {
      uXY: { value: angles.XY },
      uXZ: { value: angles.XZ },
      uXW: { value: angles.XW },
      uYZ: { value: angles.YZ },
      uYW: { value: angles.YW },
      uZW: { value: angles.ZW },
      uDistance: { value: projectionDistance },
      uProjectionWPosition: { value: projectionWPosition },
      uSlicePosition: { value: slicePosition },
      uPerspective: { value: projection === "perspective" ? 1 : 0 },
      uPointSize: { value: pointSize },
      uSliceEnabled: { value: sliceEnabled ? 1 : 0 },
      uSliceThickness: { value: sliceThickness },
    },
    vertexShader: pointVertexShader,
    fragmentShader: surface ? surfaceFragmentShader : pointFragmentShader,
    transparent: !surface,
    depthWrite: surface,
    side: surface ? THREE.DoubleSide : THREE.FrontSide,
  }), [surface]);

  useLayoutEffect(() => {
    material.uniforms.uXY.value = angles.XY;
    material.uniforms.uXZ.value = angles.XZ;
    material.uniforms.uXW.value = angles.XW;
    material.uniforms.uYZ.value = angles.YZ;
    material.uniforms.uYW.value = angles.YW;
    material.uniforms.uZW.value = angles.ZW;
    material.uniforms.uDistance.value = projectionDistance;
    material.uniforms.uProjectionWPosition.value = projectionWPosition;
    material.uniforms.uSlicePosition.value = slicePosition;
    material.uniforms.uPerspective.value = projection === "perspective" ? 1 : 0;
    material.uniforms.uPointSize.value = pointSize;
    material.uniforms.uSliceEnabled.value = sliceEnabled ? 1 : 0;
    material.uniforms.uSliceThickness.value = sliceThickness;
  }, [angles, material, projection, projectionDistance, projectionWPosition, pointSize, sliceEnabled, slicePosition, sliceThickness]);

  useEffect(() => () => geometry?.dispose(), [geometry]);
  useEffect(() => () => material.dispose(), [material]);

  if (!geometry) return null;
  return surface
    ? <mesh geometry={geometry} material={material} frustumCulled={false} />
    : <points geometry={geometry} material={material} frustumCulled={false} />;
}

function Scene(props: Props) {
  if (props.pointCloud) {
    return <PointCloud {...props} />;
  }
  if (props.viewMode === "pointCloud" || props.viewMode === "depth") return null;
  return <Tesseract {...props} />;
}

export default function Visualizer(props: Props) {
  if (props.viewMode === "video") return null;
  return (
    <Canvas
      camera={{ position: [3.4, 2.2, 4.6], fov: 42 }}
      gl={{ antialias: true, preserveDrawingBuffer: true }}
      onCreated={({ gl }) => gl.setClearColor("#090d17")}
    >
      <ambientLight intensity={0.7} />
      <Grid position={[0, -1.55, 0]} args={[10, 10]} cellSize={0.5} cellThickness={0.35} sectionSize={2} sectionThickness={0.7} sectionColor="#1c3d58" cellColor="#18283a" fadeDistance={10} fadeStrength={1} />
      <Scene {...props} />
      <OrbitControls makeDefault enableDamping dampingFactor={0.06} minDistance={2.5} maxDistance={12} />
    </Canvas>
  );
}
