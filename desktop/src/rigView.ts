import { Euler, Matrix4, Quaternion, Vector3 } from "three";

export type ViewKind = "source" | "v2" | "target";
export type RotationSpace = "local" | "parent" | "world";
export type Rotation = [number, number, number, number];
export type SkeletonView = {
  kind: ViewKind; names: string[]; parents: number[]; samples: Float32Array;
  frames: number; color: number; axes?: Float32Array;
};

export function frameOffset(view: SkeletonView, frame: number) {
  return Math.min(frame, view.frames - 1) * view.names.length;
}

export function point(view: SkeletonView, frame: number, index: number) {
  return new Vector3().fromArray(view.samples, (frameOffset(view, frame) + index) * 3);
}

export function orientation(view: SkeletonView, frame: number, index: number) {
  if (!view.axes || index < 0) return new Quaternion();
  const i = (frameOffset(view, frame) + index) * 9;
  const a = view.axes;
  return new Quaternion().setFromRotationMatrix(new Matrix4().set(
    a[i], a[i+1], a[i+2], 0, a[i+3], a[i+4], a[i+5], 0, a[i+6], a[i+7], a[i+8], 0, 0, 0, 0, 1,
  )).normalize();
}

export function localTransform(view: SkeletonView, frame: number, index: number) {
  const parent = view.parents[index];
  const inverse = orientation(view, frame, parent).invert();
  const position = point(view, frame, index);
  if (parent >= 0) position.sub(point(view, frame, parent)).applyQuaternion(inverse);
  return { position, rotation: inverse.multiply(orientation(view, frame, index)).normalize() };
}

export function applyLocalRotations(view: SkeletonView, frame: number, rotations: Record<string, Rotation>): SkeletonView {
  if (!view.axes || !Object.keys(rotations).length) return view;
  const samples = new Float32Array(view.names.length * 3);
  const axes = new Float32Array(view.names.length * 9);
  const world: { position: Vector3; rotation: Quaternion }[] = [];
  const matrix = new Matrix4();
  function evaluate(i: number) {
    if (world[i]) return world[i];
    const local = localTransform(view, frame, i);
    const delta = rotations[view.names[i]];
    if (delta) local.rotation.multiply(new Quaternion(...delta)).normalize();
    const parent = view.parents[i];
    if (parent >= 0) {
      const solved = evaluate(parent);
      local.position.applyQuaternion(solved.rotation).add(solved.position);
      local.rotation.premultiply(solved.rotation).normalize();
    }
    world[i] = local;
    local.position.toArray(samples, i * 3);
    const m = matrix.makeRotationFromQuaternion(local.rotation).elements;
    axes.set([m[0],m[4],m[8],m[1],m[5],m[9],m[2],m[6],m[10]], i * 9);
    return local;
  }
  for (let i = 0; i < view.names.length; i++) evaluate(i);
  return { ...view, samples, axes, frames: 1 };
}

export function displayReference(view: SkeletonView, reference: SkeletonView, posed: SkeletonView, hip?: string, fixedScale?: number) {
  const height = (s: SkeletonView) => {
    let low = Infinity, high = -Infinity;
    for (let i = 1; i < s.samples.length; i += 3) {
      low = Math.min(low, s.samples[i]);
      high = Math.max(high, s.samples[i]);
    }
    return {low, span:high-low};
  };
  const a = height(fixedScale === undefined ? view : posed), b = height(reference);
  const scale = fixedScale ?? (a.span > 1.e-8 && b.span > 1.e-8 ? b.span / a.span : 1);
  const origin = Math.max(0, view.names.indexOf(hip || ""));
  const center = Math.max(0, reference.names.indexOf("pelvis"));
  const x = reference.samples[center*3] - posed.samples[origin*3]*scale;
  const y = b.low - a.low*scale;
  const z = reference.samples[center*3+2] - posed.samples[origin*3+2]*scale;
  return { ...posed, samples: posed.samples.map((value,i) => value*scale + [x,y,z][i%3]) };
}

export function xyzDegrees(rotation: Quaternion) {
  const {x,y,z} = new Euler().setFromQuaternion(rotation,"ZYX");
  return [x,y,z].map(a => a * 180 / Math.PI);
}

export function xyzRotation(degrees: number[]) {
  const [x,y,z] = degrees.map(a => a * Math.PI / 180);
  return new Quaternion().setFromEuler(new Euler(x,y,z,"ZYX"));
}
