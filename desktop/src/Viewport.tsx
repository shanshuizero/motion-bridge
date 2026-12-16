import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { frameOffset, orientation, point, type RotationSpace, type SkeletonView, type ViewKind } from "./rigView";

type Tool = "select" | "rotate" | "ik";
type Layer = {
  view: SkeletonView; lines: THREE.LineSegments; points: THREE.Points;
  positions: THREE.BufferAttribute; edges: THREE.BufferAttribute;
};
type Props = {
  surfaces?: {center:number[];axes:number[][];radii:number[]}[];
  views: SkeletonView[]; frame: number; picked: string; pickKind: ViewKind; sceneKey: string;
  tool: Tool; chain?: string[]; space: RotationSpace; canRotate: boolean; canMove: boolean;
  onPick: (name: string) => void; onTool: (tool: Tool) => void;
  onRotate: (local: THREE.Quaternion) => void; onTranslate: (offset: number[]) => void;
  onManipulate: () => void; onClear: () => void;
};
type Canvas = {
  world: THREE.Scene; layers: Layer[]; selection: THREE.Mesh; guide: THREE.LineSegments;
  handle: TransformControls; anchor: THREE.Object3D;
  mount?: { rotation: THREE.Quaternion; parentInverse: THREE.Quaternion };
  fit: (selectedOnly: boolean, direction?: THREE.Vector3) => void;
};

const perspectives = {
  "透视": [2.5,.95,3.9], "前向": [0,0,1], "侧向": [1,0,0], "顶向": [0,1,.001],
};

function layer(view: SkeletonView): Layer {
  const positions = new THREE.BufferAttribute(new Float32Array(view.names.length * 3), 3);
  const edges = new THREE.BufferAttribute(new Float32Array(view.parents.filter(i => i >= 0).length * 6), 3);
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute("position", edges),
    new THREE.LineBasicMaterial({ color: view.color, transparent: true, opacity: .86 }));
  const points = new THREE.Points(new THREE.BufferGeometry().setAttribute("position", positions),
    new THREE.PointsMaterial({ color: view.color, size: .041, transparent: true, opacity: .94 }));
  lines.frustumCulled = points.frustumCulled = false;
  return { view, lines, points, positions, edges };
}

function disposeLayer(world: THREE.Scene, old: Layer) {
  for (const item of [old.lines, old.points]) {
    world.remove(item);
    item.geometry.dispose();
    (item.material as THREE.Material).dispose();
  }
}

export function Viewport(props: Props) {
  const { views, frame, picked, pickKind, sceneKey, tool, chain, space, canRotate, canMove } = props;
  const surface = useRef<HTMLDivElement>(null);
  const scene = useRef<Canvas | null>(null);
  const current = useRef(props);
  current.current = props;

  useEffect(() => {
    const host = surface.current!;
    let renderer: THREE.WebGLRenderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true }); }
    catch {
      host.dataset.error = "当前图形环境无法启动 WebGL";
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const canvas = renderer.domElement;
    host.appendChild(canvas);
    const world = new THREE.Scene();
    world.background = new THREE.Color(0x131922);
    const camera = new THREE.PerspectiveCamera(35, 1, .01, 1000);
    camera.position.set(2.5, 1.85, 3.9);
    const controls = new OrbitControls(camera, canvas);
    controls.target.set(0, .84, 0);
    controls.enableDamping = true;
    controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.DOLLY };
    world.add(new THREE.GridHelper(24, 96, 0x405062, 0x262f3d));
    const selection = new THREE.Mesh(new THREE.SphereGeometry(.029, 14, 10),
      new THREE.MeshBasicMaterial({ color: 0xffcb6e, depthTest: false }));
    selection.renderOrder = 4;
    selection.visible = false;
    const guide = new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(24),3))
        .setAttribute("color", new THREE.Float32BufferAttribute([
          1,.34,.28,1,.34,.28,.35,1,.52,.35,1,.52,.35,.63,1,.35,.63,1,1,.82,.3,1,.82,.3,
        ],3)),
      new THREE.LineBasicMaterial({vertexColors:true,depthTest:false}),
    );
    guide.renderOrder = 5;
    guide.frustumCulled = false;
    const anchor = new THREE.Object3D();
    const handle = new TransformControls(camera,canvas);
    handle.setSize(.78);
    world.add(selection,guide,anchor,handle.getHelper());
    const gfx: Canvas = {world, layers: [], selection, guide, handle, anchor, fit};
    scene.current = gfx;

    function fit(selectedOnly: boolean, direction?: THREE.Vector3) {
      const {views, frame, picked, pickKind} = current.current;
      const primary = views.find(v => v.kind === pickKind);
      const index = primary?.names.indexOf(picked) ?? -1;
      const bounds = new THREE.Box3();
      if (selectedOnly && primary && index >= 0) bounds.expandByPoint(point(primary,frame,index)).expandByScalar(.32);
      else for (const view of views) {
        for (let i=0;i<view.names.length;i++) bounds.expandByPoint(point(view,frame,i));
      }
      if (bounds.isEmpty()) return;
      const size = bounds.getBoundingSphere(new THREE.Sphere());
      const vertical = THREE.MathUtils.degToRad(camera.fov/2);
      const narrow = Math.min(vertical,Math.atan(Math.tan(vertical)*camera.aspect));
      const distance = Math.max(size.radius,.14)/Math.sin(narrow)*1.12;
      const view = direction || camera.position.clone().sub(controls.target);
      controls.target.copy(size.center);
      camera.position.copy(size.center).addScaledVector(view.normalize(),distance);
      camera.far = Math.max(1000,distance*5);
      camera.updateProjectionMatrix();
      controls.update();
    }

    let gesture: { origin: THREE.Vector3; gizmoInverse: THREE.Quaternion;
      rotation: THREE.Quaternion; parentInverse: THREE.Quaternion } | undefined;
    let usedHandle = false;
    handle.addEventListener("mouseDown", () => {
      if (!gfx.mount) return;
      usedHandle = true;
      gesture = { ...gfx.mount, origin:anchor.position.clone(), gizmoInverse:anchor.quaternion.clone().invert() };
      current.current.onManipulate();
    });
    handle.addEventListener("objectChange", () => {
      if (!gesture || handle.mode !== "rotate") return;
      // Convert the actual gizmo rotation to world, then back to the joint's parent.
      const local = gesture.parentInverse.clone().multiply(anchor.quaternion)
        .multiply(gesture.gizmoInverse).multiply(gesture.rotation).normalize();
      current.current.onRotate(local);
    });
    handle.addEventListener("mouseUp", () => {
      if (gesture && handle.mode === "translate") {
        current.current.onTranslate(anchor.position.clone().sub(gesture.origin).toArray());
        anchor.position.copy(gesture.origin);
      }
      gesture = undefined;
    });
    const size = () => {
      const { width, height } = host.getBoundingClientRect();
      if (!width || !height) return;
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(size);
    observer.observe(host);
    size();

    let navigation = false;
    let down: [number,number] = [0,0];
    function start(e: PointerEvent) {
      host.focus({preventScroll:true});
      navigation = e.altKey || e.pointerType === "touch";
      controls.enabled = navigation;
      handle.enabled = !navigation && e.button === 0;
      down = [e.clientX,e.clientY];
      usedHandle = false;
      if (e.altKey) e.preventDefault();
    }
    function end(e: PointerEvent) {
      controls.enabled = true;
      handle.enabled = true;
      if (navigation || usedHandle || e.button !== 0 || Math.hypot(e.clientX-down[0],e.clientY-down[1])>5) return;
      const { views, frame, pickKind } = current.current;
      const selected = views.find(v => v.kind === pickKind);
      if (!selected) return;
      const rect = canvas.getBoundingClientRect();
      let best = 12, name = "";
      for (let i=0;i<selected.names.length;i++) {
        const p = point(selected,frame,i).project(camera);
        if (p.z < -1 || p.z > 1) continue;
        const distance = Math.hypot(rect.left+(p.x+1)*rect.width/2-e.clientX,
          rect.top+(1-p.y)*rect.height/2-e.clientY);
        if (distance < best) { best = distance; name = selected.names[i]; }
      }
      current.current.onPick(name);
    }
    function cancel() {
      if (gesture && handle.mode === "rotate") {
        current.current.onRotate(gesture.parentInverse.clone().multiply(gesture.rotation).normalize());
      }
      gesture = undefined;
      handle.pointerUp(null);
      controls.enabled = handle.enabled = true;
    }
    canvas.addEventListener("pointerdown",start,true);
    canvas.addEventListener("pointerup",end);
    canvas.addEventListener("pointercancel",cancel);
    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(world, camera);
    });
    return () => {
      observer.disconnect();
      renderer.setAnimationLoop(null);
      canvas.removeEventListener("pointerdown",start,true);
      canvas.removeEventListener("pointerup",end);
      canvas.removeEventListener("pointercancel",cancel);
      world.remove(handle.getHelper());
      handle.dispose();
      controls.dispose();
      world.traverse(o => {
        if ("geometry" in o) (o.geometry as THREE.BufferGeometry).dispose();
        if ("material" in o) (o.material as THREE.Material).dispose();
      });
      renderer.dispose();
      canvas.remove();
      scene.current = null;
    };
  }, []);

  useEffect(() => {
    const world=scene.current?.world;
    if (!world || !props.surfaces?.length) return;
    const geometry=new THREE.SphereGeometry(1,16,10);
    const material=new THREE.MeshBasicMaterial({color:0x7799bb,wireframe:true,transparent:true,opacity:.22});
    const meshes=props.surfaces.map(s=>{
      const m=new THREE.Mesh(geometry,material),a=s.axes;
      m.quaternion.setFromRotationMatrix(new THREE.Matrix4().set(a[0][0],a[0][1],a[0][2],0,a[1][0],a[1][1],a[1][2],0,a[2][0],a[2][1],a[2][2],0,0,0,0,1));
      m.scale.fromArray(s.radii); m.position.fromArray(s.center); world.add(m); return m;
    });
    return ()=>{world.remove(...meshes);geometry.dispose();material.dispose();};
  },[props.surfaces]);

  useEffect(() => {
    const gfx = scene.current;
    if (!gfx) return;
    if (gfx.layers.length !== views.length || gfx.layers.some(({view},i) =>
      view.kind !== views[i].kind || view.names !== views[i].names || view.parents !== views[i].parents)) {
      for (const old of gfx.layers) disposeLayer(gfx.world,old);
      gfx.layers = views.map(layer);
      for (const item of gfx.layers) gfx.world.add(item.lines,item.points);
    }
    gfx.layers.forEach(({positions,edges},i) => {
      const data = views[i], start = frameOffset(data,frame)*3;
      const points = data.samples.subarray(start,start+data.names.length*3);
      (positions.array as Float32Array).set(points);
      let edge = 0;
      data.parents.forEach((parent,i) => {
        if (parent < 0) return;
        (edges.array as Float32Array).set(points.subarray(parent*3,parent*3+3),edge);
        (edges.array as Float32Array).set(points.subarray(i*3,i*3+3),edge+3);
        edge += 6;
      });
      positions.needsUpdate = edges.needsUpdate = true;
    });
    const view = views.find(v=>v.kind === pickKind);
    const selected = view?.names.indexOf(picked) ?? -1;
    const display = tool === "ik" && canMove && chain ? view?.names.indexOf(chain[2]) ?? -1 : selected;
    gfx.selection.visible = !!view && selected >= 0;
    gfx.guide.visible = !!view && display >= 0;
    if (!view || display < 0) {
      gfx.handle.detach();
      return;
    }
    if (selected >= 0) gfx.selection.position.copy(point(view,frame,selected));
    const origin = point(view,frame,display), q = orientation(view,frame,display);
    const positions = gfx.guide.geometry.getAttribute("position");
    for (let i=0;i<3;i++) {
      const tip = new THREE.Vector3().setComponent(i,.16).applyQuaternion(q).add(origin);
      positions.setXYZ(2*i,origin.x,origin.y,origin.z);
      positions.setXYZ(2*i+1,tip.x,tip.y,tip.z);
    }
    const indices = chain?.map(n => view.names.indexOf(n));
    if (tool === "ik" && indices?.every(i => i>=0)) {
      const [first,mid,last] = indices.map(i => point(view,frame,i));
      const chord = last.sub(first).normalize();
      const bend = mid.clone().sub(first);
      bend.addScaledVector(chord,-bend.dot(chord));
      const pole = mid.clone().addScaledVector(bend.normalize(),.27);
      positions.setXYZ(6,mid.x,mid.y,mid.z);
      positions.setXYZ(7,pole.x,pole.y,pole.z);
    } else {
      positions.setXYZ(6,origin.x,origin.y,origin.z);
      positions.setXYZ(7,origin.x,origin.y,origin.z);
    }
    positions.needsUpdate = true;
    if (gfx.handle.dragging) return;
    if (tool === "select" || tool === "rotate" && !canRotate || tool === "ik" && !canMove) {
      gfx.handle.detach();
      return;
    }
    const parent = orientation(view,frame,view.parents[display]);
    gfx.mount = {rotation:q,parentInverse:parent.clone().invert()};
    gfx.anchor.position.copy(origin);
    gfx.anchor.quaternion.copy(space === "world" || tool === "ik" ? new THREE.Quaternion() : space === "parent" ? parent : q);
    gfx.handle.setMode(tool === "ik" ? "translate" : "rotate");
    gfx.handle.setSpace(tool === "ik" || space === "world" ? "world" : "local");
    gfx.handle.attach(gfx.anchor);
  }, [views,frame,picked,pickKind,chain,tool,space,canRotate,canMove]);

  useEffect(() => { if (sceneKey) scene.current?.fit(false,new THREE.Vector3(...perspectives["透视"])); }, [sceneKey]);

  return <>
    <div ref={surface} tabIndex={0} className="viewport-canvas" aria-label="三维骨架视窗" onKeyDown={e => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const key = e.key.toLowerCase();
      if (key === "a" || key === "f") scene.current?.fit(key === "f");
      else if (key === "q" || key === "e") props.onTool(key === "q" ? "select" : "rotate");
      else if (key === "w" && pickKind === "v2") props.onTool("ik");
      else if (key === "escape" && !scene.current?.handle.dragging) props.onClear();
      else return;
      e.preventDefault();
    }} />
    <div className="view-presets" aria-label="观察方向">
      {Object.entries(perspectives).map(([name,vector]) => <button key={name} disabled={!views.length} onClick={() => {
        scene.current?.fit(false,new THREE.Vector3(...vector));
        surface.current?.focus({preventScroll:true});
      }}>{name}</button>)}
    </div>
  </>;
}
