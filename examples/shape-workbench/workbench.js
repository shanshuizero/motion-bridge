"use strict";

const $ = (id) => document.getElementById(id);
const vector = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const radians = (degrees) => degrees * Math.PI / 180;
const smooth = (a, b, x) => THREE.MathUtils.smoothstep(x, a, b);
const sides = ["L", "R"];
const signs = { L: 1, R: -1 };
const up = vector(0, 1, 0);
const forward = vector(0, 0, 1);

const neutral = {
  chestWidth: .34, chestDepth: .23, shoulderWidth: .40, hipWidth: .27,
  armSize: 1, legSize: 1, partnerWidth: .35,
  L: { upperArm: .2498433, forearm: .2374480, thigh: .4475879, calf: .39, palmRoll: 0, footYaw: 8, footPitch: 0 },
  R: { upperArm: .2498437, forearm: .2374476, thigh: .4475880, calf: .3900001, palmRoll: 0, footYaw: 8, footPitch: 0 },
};

const presets = {
  reference: {},
  broad: { chestWidth: .49, chestDepth: .33, shoulderWidth: .49, hipWidth: .35, armSize: 1.22, legSize: 1.16,
    arms: [ .23, .21 ] },
  slim: { chestWidth: .29, chestDepth: .185, shoulderWidth: .37, hipWidth: .235, armSize: .80, legSize: .84,
    arms: [ .32, .29 ] },
};

const fields = {
  shape: [
    ["chestWidth", "胸廓宽度", .23, .62, .005, "cm"],
    ["chestDepth", "胸廓厚度", .14, .42, .005, "cm"],
    ["shoulderWidth", "肩关节间距", .28, .64, .005, "cm"],
    ["hipWidth", "髋关节间距", .18, .46, .005, "cm"],
    ["armSize", "手臂粗细", .6, 1.6, .02, "%"],
    ["legSize", "腿部粗细", .6, 1.6, .02, "%"],
    ["partnerWidth", "拥抱对象宽度", .24, .62, .005, "cm"],
  ],
  length: [
    ["upperArm", "大臂长度", .18, .42, .0001, "cm"],
    ["forearm", "前臂长度", .16, .40, .0001, "cm"],
    ["thigh", "大腿长度", .30, .61, .0001, "cm"],
    ["calf", "小腿长度", .26, .56, .0001, "cm"],
  ],
  axis: [
    ["palmRoll", "手掌绕长轴", -90, 90, 1, "°"],
    ["footYaw", "脚掌偏航（外展为正）", -45, 45, 1, "°"],
    ["footPitch", "脚掌俯仰（抬趾为正）", -30, 30, 1, "°"],
  ],
};

let shape = structuredClone(neutral);
let mode = "hug", method = "adapt", panel = "shape", activeSide = "both";
let phase = .72, playing = false, showBones = true, showAxes = true;
let yaw = radians(36), elevation = radians(12), zoom = 1;
const duration = 3.6;

function body(values) {
  const hipY = .112 + .96 * Math.min(...sides.map((side) => values[side].thigh + values[side].calf));
  const shoulderY = hipY + .485;
  const chest = { center: vector(0, shoulderY - .105, .012),
    radii: vector(values.chestWidth / 2, .211, values.chestDepth / 2) };
  const partner = { center: vector(0, shoulderY - .10, values.chestDepth / 2 + .151),
    radii: vector(values.partnerWidth / 2, .203, .114) };
  return { hipY, shoulderY, chest, partner };
}

function solveChain(start, desired, upper, lower, pole, roll = 0) {
  const line = desired.clone().sub(start);
  const rawDistance = line.length();
  const axis = rawDistance > 1e-6 ? line.multiplyScalar(1 / rawDistance) : forward.clone();
  const d = clamp(rawDistance, Math.abs(upper - lower) + .002, upper + lower - .001);
  const along = (upper * upper - lower * lower + d * d) / (2 * d);
  const bend = Math.sqrt(Math.max(0, upper * upper - along * along));
  const lateral = pole.clone().addScaledVector(axis, -pole.dot(axis));
  if (lateral.lengthSq() < 1e-8) lateral.crossVectors(axis, Math.abs(axis.y) < .9 ? up : forward);
  lateral.normalize().applyAxisAngle(axis, roll);
  return {
    start,
    mid: start.clone().addScaledVector(axis, along).addScaledVector(lateral, bend),
    tip: start.clone().addScaledVector(axis, d),
    desired,
  };
}

function ellipsoidDistance(point, bodyPart) {
  const local = point.clone().sub(bodyPart.center);
  const scaled = local.divide(bodyPart.radii);
  const k0 = scaled.length();
  const k1 = scaled.divide(bodyPart.radii).length();
  if (k1 < 1e-9) return -Math.min(bodyPart.radii.x, bodyPart.radii.y, bodyPart.radii.z);
  return k0 * (k0 - 1) / k1;
}

function overlap(chain, geometry, size) {
  // ponytail: sample tapered arm proxies against the two chest ellipsoids.
  // An offline mesh pass would also inspect hands, clothing, and swept surface.
  let penetration = 0;
  const tests = [
    [chain.start, chain.mid, [ .32, .52, .72, .91 ], .052],
    [chain.mid, chain.tip, [ 0, .2, .4, .6, .8, 1 ], .039],
  ];
  for (const [a, b, times, radius] of tests) {
    for (const t of times) {
      const point = a.clone().lerp(b, t);
      for (const item of [geometry.chest, geometry.partner]) {
        const jointRadius = radius * (1 - .21 * t) * size;
        penetration = Math.max(penetration, jointRadius - ellipsoidDistance(point, item));
      }
    }
  }
  return penetration;
}

function hugGoal(side, values, geometry, amount, adjustment = 0) {
  const sign = signs[side], limb = values[side];
  const span = limb.upperArm + limb.forearm;
  const open = vector(sign * (values.shoulderWidth / 2 + .84 * span),
    geometry.shoulderY - .20 - (side === "L" ? 0 : .035), .12);
  const angle = .90 + amount * .34 + adjustment;
  const { center, radii } = geometry.partner;
  const local = vector(sign * radii.x * Math.cos(angle), 0, radii.z * Math.sin(angle));
  const normal = vector(local.x / (radii.x * radii.x), 0, local.z / (radii.z * radii.z)).normalize();
  const closed = center.clone().add(local).addScaledVector(normal, .038 * values.armSize);
  closed.y += side === "L" ? .022 : -.066;
  return { point: open.lerp(closed, amount), normal };
}

function elbowAngle(chain) {
  const a = chain.start.clone().sub(chain.mid), b = chain.tip.clone().sub(chain.mid);
  return THREE.MathUtils.radToDeg(a.angleTo(b));
}

function hugArms(values, geometry, t, adapt) {
  const amount = smooth(.08, .56, t) * (1 - smooth(.75, .97, t));
  const inputGeometry = body(neutral);
  const preferred = Object.fromEntries(sides.map((side) => [side,
    adapt ? hugGoal(side, values, geometry, amount) : hugGoal(side, neutral, inputGeometry, amount)
  ]));
  const intendedSpan = preferred.L.point.distanceTo(preferred.R.point);
  const candidates = sides.map((side) => {
    const sign = signs[side], limb = values[side];
    const start = vector(sign * values.shoulderWidth / 2, geometry.shoulderY, .01);
    const pole = vector(sign * (.34 + .75 * amount), -.77, -.32);
    const choices = [];
    for (const shift of adapt && amount > .1 ? [0, -.23, .23, -.44, .44] : [0]) {
      const goal = adapt ? hugGoal(side, values, geometry, amount, shift) : preferred[side];
      for (const turn of adapt ? [0, -.22, .22, -.45, .45, -.72, .72, -1, 1, -1.3, 1.3] : [0]) {
        const chain = solveChain(start, goal.point, limb.upperArm, limb.forearm, pole, turn);
        const penetration = overlap(chain, geometry, values.armSize);
        const residual = chain.tip.distanceTo(goal.point);
        const flexion = radians(elbowAngle(chain));
        const bendTarget = radians(151 - 41 * amount);
        const cost = 18 * residual ** 2 + 62 * penetration ** 2 +
          .018 * (flexion - bendTarget) ** 2 + .026 * shift ** 2 + .008 * turn ** 2;
        choices.push({ ...chain, penetration, residual, cost, palmNormal: goal.normal.clone().negate(), amount });
      }
    }
    return choices.sort((a, b) => a.cost - b.cost).slice(0, 8);
  });
  let pair, best = Infinity;
  for (const left of candidates[0]) {
    for (const right of candidates[1]) {
      const distance = left.tip.distanceTo(right.tip);
      const height = left.tip.y - right.tip.y - (preferred.L.point.y - preferred.R.point.y);
      const cost = left.cost + right.cost + 3 * (distance - intendedSpan) ** 2 + 1.5 * height ** 2
        + 30 * Math.max(0, .075 - distance) ** 2;
      if (cost < best) {
        best = cost;
        pair = { L: left, R: right };
      }
    }
  }
  return pair;
}

function referenceArm(side, g) {
  const sign = signs[side], limb = shape[side];
  const start = vector(sign * shape.shoulderWidth / 2, g.shoulderY, .01);
  const mid = start.clone().add(vector(sign * limb.upperArm, 0, 0));
  return {
    start, mid, tip: mid.clone().add(vector(sign * limb.forearm, 0, 0)),
    amount: 0, palmNormal: vector(0, -1, 0), residual: 0, penetration: 0,
  };
}

function footAxes(side) {
  const foot = shape[side];
  const heading = new THREE.Quaternion().setFromAxisAngle(up, signs[side] * radians(foot.footYaw));
  const pitch = new THREE.Quaternion().setFromAxisAngle(vector(1, 0, 0), -radians(foot.footPitch));
  return heading.multiply(pitch);
}

function handAxes(chain, roll) {
  const y = chain.tip.clone().sub(chain.mid).normalize();
  const z = vector(0, -1, 0).lerp(chain.palmNormal, chain.amount);
  z.addScaledVector(y, -z.dot(y));
  if (z.lengthSq() < 1e-8) z.copy(forward).addScaledVector(y, -forward.dot(y));
  z.normalize().applyAxisAngle(y, radians(roll));
  const x = vector().crossVectors(y, z).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

function createScene() {
  const scene = new THREE.Scene();
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setClearColor(0x0e141d, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute("aria-label", "三维人体代理。方向键旋转，滚轮缩放");
  $("viewport").prepend(renderer.domElement);

  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .02, 30);
  scene.add(new THREE.HemisphereLight(0xd9e7ff, 0x2e2b44, 2.3));
  const key = new THREE.DirectionalLight(0xf7e5ff, 2.4);
  key.position.set(-3, 4, 3.5);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x7cb9ff, 1.7);
  rim.position.set(2.2, 3, -3.1);
  scene.add(rim);
  const grid = new THREE.GridHelper(8, 40, 0x455169, 0x283649);
  grid.material.transparent = true;
  grid.material.opacity = .68;
  scene.add(grid);

  const skin = new THREE.MeshStandardMaterial({ color: 0x7764b6, roughness: .68, metalness: .12 });
  const torsoSkin = skin.clone();
  torsoSkin.color.setHex(0x8d7ac9);
  const jointSkin = skin.clone();
  jointSkin.color.setHex(0x735eae);
  const partnerSkin = new THREE.MeshStandardMaterial({ color: 0x45c6ba, emissive: 0x12554e,
    transparent: true, opacity: .23, depthWrite: false, roughness: .44 });
  const boneMat = new THREE.LineBasicMaterial({ color: 0xd4c7ff, transparent: true, opacity: .82, depthTest: false });
  const pointMat = new THREE.MeshBasicMaterial({ color: 0xe4dbff, depthTest: false });
  const goalMat = new THREE.MeshBasicMaterial({ color: 0x88f8e8, wireframe: true, depthTest: false });
  const errorMat = new THREE.LineDashedMaterial({ color: 0xf8be9c, dashSize: .016, gapSize: .011, depthTest: false });
  const unitSphere = new THREE.SphereGeometry(1, 28, 18);
  const unitTube = new THREE.LatheGeometry([
    [0, -.5], [.66, -.5], [.9, -.465], [1, -.40], [1, -.28],
    [.84, .30], [.79, .41], [.66, .47], [.43, .50], [0, .50],
  ].map(([r, y]) => new THREE.Vector2(r, y)), 24);
  const bones = new THREE.Group(), arrows = new THREE.Group(), contact = new THREE.Group();
  scene.add(bones, arrows, contact);

  function mesh(geometry, material, parent = scene) {
    const item = new THREE.Mesh(geometry, material);
    parent.add(item);
    return item;
  }
  function ellipsoid(item, center, radii, quat) {
    item.position.copy(center);
    item.scale.copy(radii);
    item.quaternion.copy(quat || new THREE.Quaternion());
  }
  function limbTube(item, a, b, radius) {
    const direction = b.clone().sub(a), length = direction.length();
    item.position.copy(a).addScaledVector(direction, .5);
    item.quaternion.setFromUnitVectors(up, direction.normalize());
    item.scale.set(radius, length, radius);
  }
  function line(material, group) {
    const buffer = new THREE.BufferGeometry();
    buffer.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const item = new THREE.Line(buffer, material);
    item.frustumCulled = false;
    item.renderOrder = 4;
    group.add(item);
    return item;
  }
  function segment(item, a, b) {
    const position = item.geometry.attributes.position;
    position.setXYZ(0, a.x, a.y, a.z);
    position.setXYZ(1, b.x, b.y, b.z);
    position.needsUpdate = true;
    if (item.material.isLineDashedMaterial) item.computeLineDistances();
  }
  function marker(color) {
    const item = new THREE.ArrowHelper(up, vector(), .16, color, .033, .019);
    item.renderOrder = 5;
    item.traverse(o => {
      if (o.material) {
        o.material.depthTest = false;
        o.renderOrder = 5;
      }
    });
    arrows.add(item);
    return item;
  }
  function setMarker(item, position, axis) {
    item.position.copy(position);
    item.setDirection(axis);
  }
  function point(position, item) {
    ellipsoid(item, position, vector(.012, .012, .012));
    item.renderOrder = 5;
  }

  const chest = mesh(unitSphere, torsoSkin);
  const abdomen = mesh(unitSphere, skin);
  const hips = mesh(unitSphere, torsoSkin);
  const neck = mesh(unitTube, skin);
  const head = mesh(unitSphere, torsoSkin);
  const nose = mesh(unitSphere, torsoSkin);
  const otherTorso = mesh(unitSphere, partnerSkin, contact);
  const otherHead = mesh(unitSphere, partnerSkin, contact);
  const otherHips = mesh(unitSphere, partnerSkin, contact);
  [otherTorso, otherHead, otherHips].forEach(m => { m.renderOrder = 3; });
  const spine = Array.from({ length: 3 }, () => line(boneMat, bones));
  const arm = {}, leg = {};
  for (const side of sides) {
    arm[side] = {
      shoulder: mesh(unitSphere, jointSkin), elbow: mesh(unitSphere, jointSkin),
      upper: mesh(unitTube, skin), fore: mesh(unitTube, skin), palm: mesh(unitSphere, torsoSkin),
      fingers: Array.from({ length: 4 }, () => mesh(unitSphere, skin)),
      thumb: mesh(unitSphere, skin), goal: mesh(unitSphere, goalMat, contact),
      error: line(errorMat, contact), bone: [line(boneMat, bones), line(boneMat, bones)],
      joints: Array.from({ length: 3 }, () => mesh(unitSphere, pointMat, bones)),
      axis: marker(0xf5c98f), aim: marker(0xd8c7ff),
    };
    leg[side] = {
      thigh: mesh(unitTube, skin), calf: mesh(unitTube, skin),
      knee: mesh(unitSphere, jointSkin), foot: mesh(unitSphere, torsoSkin), toe: mesh(unitSphere, torsoSkin),
      bone: [line(boneMat, bones), line(boneMat, bones)],
      joints: Array.from({ length: 3 }, () => mesh(unitSphere, pointMat, bones)),
      axis: marker(0x74e7d7),
    };
  }

  let lastWidth = 0, lastHeight = 0;
  function draw(geometry, arms) {
    const { hipY, shoulderY } = geometry;
    const top = shoulderY + .311;
    ellipsoid(chest, geometry.chest.center, geometry.chest.radii);
    ellipsoid(abdomen, vector(0, hipY + .195, -.002),
      vector(Math.max(.115, .40 * shape.chestWidth), .206, .42 * shape.chestDepth));
    ellipsoid(hips, vector(0, hipY + .031, -.015),
      vector(shape.hipWidth * .62, .134, shape.chestDepth * .50));
    limbTube(neck, vector(0, shoulderY + .016, -.012), vector(0, shoulderY + .19, -.017), .055);
    ellipsoid(head, vector(0, shoulderY + .195, -.013), vector(.089, .118, .089));
    ellipsoid(nose, vector(0, shoulderY + .18, .071), vector(.026, .035, .032));
    ellipsoid(otherTorso, geometry.partner.center, geometry.partner.radii);
    ellipsoid(otherHead, geometry.partner.center.clone().add(vector(0, .275, .008)), vector(.081, .108, .08));
    ellipsoid(otherHips, geometry.partner.center.clone().add(vector(0, -.25, .005)),
      vector(geometry.partner.radii.x * .84, .15, .10));
    contact.visible = mode === "hug";
    bones.visible = showBones;
    arrows.visible = showAxes;
    const spinePoints = [vector(0, hipY, 0), vector(0, hipY + .20, 0),
      vector(0, shoulderY, .012), vector(0, shoulderY + .205, -.014)];
    spine.forEach((item, i) => segment(item, spinePoints[i], spinePoints[i + 1]));

    for (const side of sides) {
      const s = signs[side], a = arm[side], chain = arms[side], l = leg[side], dimensions = shape[side];
      const armR = shape.armSize, legR = shape.legSize;
      limbTube(a.upper, chain.start, chain.mid, .052 * armR);
      limbTube(a.fore, chain.mid, chain.tip, .039 * armR);
      ellipsoid(a.shoulder, chain.start, vector(.058, .061, .055).multiplyScalar(armR));
      ellipsoid(a.elbow, chain.mid, vector(.038, .043, .040).multiplyScalar(armR));
      const hand = handAxes(chain, dimensions.palmRoll);
      const atHand = (x, y, z) => vector(x, y, z).applyQuaternion(hand).add(chain.tip);
      ellipsoid(a.palm, atHand(0, .043, 0), vector(.041, .057, .019), hand);
      a.fingers.forEach((finger, i) => {
        const span = [ .031, .040, .037, .027 ][i];
        ellipsoid(finger, atHand((i - 1.5) * .018, .084 + span / 2, -.002), vector(.009, span, .011), hand);
      });
      ellipsoid(a.thumb, atHand(-s * .036, .038, -.008), vector(.016, .038, .014), hand);
      setMarker(a.axis, atHand(0, .055, .021), forward.clone().applyQuaternion(hand));
      setMarker(a.aim, chain.tip, up.clone().applyQuaternion(hand));
      ellipsoid(a.goal, chain.desired || chain.tip, vector(.022, .022, .022));
      a.goal.renderOrder = 6;
      segment(a.error, chain.tip, chain.desired || chain.tip);
      segment(a.bone[0], chain.start, chain.mid);
      segment(a.bone[1], chain.mid, chain.tip);
      [chain.start, chain.mid, chain.tip].forEach((pos, i) => point(pos, a.joints[i]));

      const start = vector(s * shape.hipWidth / 2, hipY, -.006);
      const dest = vector(s * (shape.hipWidth * .58 + .012), .105, -.015);
      const legChain = solveChain(start, dest, dimensions.thigh, dimensions.calf, forward);
      limbTube(l.thigh, start, legChain.mid, .076 * legR);
      limbTube(l.calf, legChain.mid, legChain.tip, .053 * legR);
      ellipsoid(l.knee, legChain.mid, vector(.056, .06, .054).multiplyScalar(legR));
      const foot = footAxes(side);
      const atFoot = (x, y, z) => vector(x, y, z).applyQuaternion(foot).add(legChain.tip);
      ellipsoid(l.foot, atFoot(0, -.045, .076), vector(.057, .047, .126), foot);
      ellipsoid(l.toe, atFoot(0, -.047, .147), vector(.054, .035, .065), foot);
      setMarker(l.axis, atFoot(0, -.009, .081), forward.clone().applyQuaternion(foot));
      segment(l.bone[0], start, legChain.mid);
      segment(l.bone[1], legChain.mid, legChain.tip);
      [start, legChain.mid, legChain.tip].forEach((pos, i) => point(pos, l.joints[i]));
    }
    const width = $("viewport").clientWidth, height = $("viewport").clientHeight;
    if (width < 2 || height < 2) return;
    if (width !== lastWidth || height !== lastHeight) {
      renderer.setSize(width, height, false);
      [lastWidth, lastHeight] = [width, height];
    }
    const sceneCenter = vector(0, top * .49, .10);
    const halfHeight = Math.max(top * .63, (shape.shoulderWidth + 2.3 * Math.max(
      shape.L.upperArm + shape.L.forearm, shape.R.upperArm + shape.R.forearm)) / (2 * width / height)) / zoom;
    camera.left = -halfHeight * width / height;
    camera.right = -camera.left;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.position.copy(sceneCenter).add(vector(
      4.8 * Math.sin(yaw) * Math.cos(elevation), 4.8 * Math.sin(elevation), 4.8 * Math.cos(yaw) * Math.cos(elevation)));
    camera.lookAt(sceneCenter);
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
  }
  return { canvas: renderer.domElement, draw };
}

let viewport;
try {
  viewport = createScene();
} catch (error) {
  $("scene-message").hidden = false;
  $("scene-message").textContent = "三维预览需要浏览器启用 WebGL。参数仍可查看及导出。";
  console.warn("Motion Bridge WebGL initialization:", error.message);
}

let animation = 0;
function rerender() {
  if (animation) return;
  animation = requestAnimationFrame(() => {
    animation = 0;
    const geometry = body(shape);
    const arms = mode === "hug"
      ? hugArms(shape, geometry, phase, method === "adapt")
      : Object.fromEntries(sides.map((side) => [side, referenceArm(side, geometry)]));
    viewport?.draw(geometry, arms);
    setValue("hand-separation", arms.L.tip.distanceTo(arms.R.tip), false);
    setValue("wrist-error", Math.max(arms.L.residual, arms.R.residual), true);
    setValue("penetration", Math.max(arms.L.penetration, arms.R.penetration), true);
    $("left-elbow").textContent = elbowAngle(arms.L).toFixed(1) + "°";
    $("right-elbow").textContent = elbowAngle(arms.R).toFixed(1) + "°";
  });
}

function setValue(id, value, warn) {
  const item = $(id);
  item.textContent = (value * 100).toFixed(1) + " cm";
  item.classList.toggle("warn", warn && value >= .005);
}

function refreshSliders() {
  $("side-select").hidden = panel === "shape";
  $("inspector-note").textContent = {
    shape: "标准预设使用当前 MetaHuman 的实测段长。胸腹轮廓与对象为示意代理。",
    length: "长度变化会重新定位膝和腕。双侧模式一次写入左右两侧。",
    axis: "金色箭头为掌面法向，紫色为手指长轴，青色为脚掌前向。",
  }[panel];
  $("sliders").replaceChildren(...fields[panel].map(([key, title, min, max, step, units]) => {
    const label = document.createElement("label");
    const heading = document.createElement("span");
    const name = document.createElement("b");
    const value = document.createElement("output");
    const input = document.createElement("input");
    label.className = "slider";
    name.textContent = title;
    heading.append(name, value);
    input.type = "range";
    input.id = key;
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    value.setAttribute("for", input.id);
    const keys = activeSide === "both" ? sides : [activeSide];
    const format = x => (units === "°" ? x.toFixed(0) : (x * 100).toFixed(units === "%" ? 0 : 1))
      + (units === "cm" ? " cm" : units);
    const display = () => {
      if (panel === "shape") return format(shape[key]);
      const numbers = keys.map(side => format(shape[side][key]));
      return new Set(numbers).size === 1 ? numbers[0] : numbers.join(" / ");
    };
    const current = panel === "shape" ? shape[key] : shape[keys[0]][key];
    input.value = String(current);
    value.textContent = display();
    input.addEventListener("input", () => {
      const numeric = Number(input.value);
      if (panel === "shape") shape[key] = numeric;
      else keys.forEach(side => { shape[side][key] = numeric; });
      value.textContent = display();
      $("preset").value = "custom";
      rerender();
    });
    label.append(heading, input);
    return label;
  }));
}

function loadPreset(name) {
  shape = structuredClone(neutral);
  const { arms, ...changes } = presets[name];
  Object.assign(shape, changes);
  if (arms) {
    sides.forEach(side => { [shape[side].upperArm, shape[side].forearm] = arms; });
  }
  $("preset").value = name;
  refreshSliders();
  rerender();
}

function choices(group, onChange) {
  const buttons = Array.from(document.querySelectorAll("[data-" + group + "]"));
  for (const button of buttons) {
    button.addEventListener("click", () => {
      buttons.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
      onChange(button.dataset[group]);
    });
  }
}

function toggle(id, change) {
  const button = $(id);
  button.addEventListener("click", () => {
    const next = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", String(next));
    change(next);
    rerender();
  });
}

function setPhase(next) {
  phase = clamp(next, 0, 1);
  $("phase").value = String(Math.round(100 * phase));
  $("phase-value").textContent = $("phase").value + "%";
  rerender();
}

let playbackFrame = 0;
function setPlaying(next) {
  cancelAnimationFrame(playbackFrame);
  playing = next;
  $("play").setAttribute("aria-pressed", String(next));
  $("play").textContent = playing ? "暂停" : "播放";
  if (!next) return;
  const start = performance.now() - phase * duration * 1000;
  function tick(now) {
    if (!playing) return;
    setPhase(((now - start) / (duration * 1000)) % 1);
    playbackFrame = requestAnimationFrame(tick);
  }
  playbackFrame = requestAnimationFrame(tick);
}

choices("mode", value => {
  mode = value;
  $("comparison").hidden = mode !== "hug";
  $("timeline").hidden = mode !== "hug";
  $("metrics").hidden = mode !== "hug";
  $("elbows").hidden = mode !== "hug";
  document.querySelectorAll(".contact-legend").forEach(item => { item.hidden = mode !== "hug"; });
  if (mode !== "hug") setPlaying(false);
  rerender();
});
choices("method", value => { method = value; rerender(); });
choices("panel", value => { panel = value; refreshSliders(); });
choices("side", value => { activeSide = value; refreshSliders(); });
choices("view", value => {
  const views = { front: [0, 3], side: [90, 3], oblique: [36, 12] };
  [yaw, elevation] = views[value].map(radians);
  zoom = 1;
  rerender();
});
toggle("skeleton", value => { showBones = value; });
toggle("axes", value => { showAxes = value; });
$("preset").addEventListener("change", event => {
  if (event.target.value !== "custom") loadPreset(event.target.value);
});
$("phase").addEventListener("input", event => {
  setPlaying(false);
  setPhase(Number(event.target.value) / 100);
});
$("play").addEventListener("click", () => setPlaying(!playing));
$("reset").addEventListener("click", () => {
  loadPreset("reference");
  document.querySelector('[data-mode="hug"]').click();
  document.querySelector('[data-method="adapt"]').click();
  document.querySelector('[data-view="oblique"]').click();
  setPlaying(false);
  setPhase(.72);
});
$("export").addEventListener("click", () => {
  const { armSize, legSize, partnerWidth, L, R, ...dimensions } = shape;
  const profile = {
    schema: "motion-bridge.shape-workbench.preview@1", units: { length: "m", angle: "degree" },
    axes: { up: "+Y", forward: "+Z", left: "+X" },
    reference: { asset: "base_rig_male_170cm.fbx", source: "solver_rig.json", geometry: "procedural_proxy" },
    dimensions, limb_radius_scale: { arm: armSize, leg: legSize }, limbs: { L, R }, demonstration: { partnerWidth },
  };
  const blob = new Blob([JSON.stringify(profile, null, 2) + "\n"], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "motion-bridge-shape-preview.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1500);
});

if (viewport) {
  let pointer = null;
  const moveCamera = (dx, dy) => {
    yaw -= dx * .008;
    elevation = clamp(elevation + dy * .006, -1.05, 1.15);
    document.querySelectorAll("[data-view]").forEach(item => item.setAttribute("aria-pressed", "false"));
    rerender();
  };
  viewport.canvas.addEventListener("pointerdown", event => {
    viewport.canvas.setPointerCapture(event.pointerId);
    pointer = [event.clientX, event.clientY];
  });
  viewport.canvas.addEventListener("pointermove", event => {
    if (!pointer) return;
    moveCamera(event.clientX - pointer[0], event.clientY - pointer[1]);
    pointer = [event.clientX, event.clientY];
  });
  viewport.canvas.addEventListener("lostpointercapture", () => { pointer = null; });
  viewport.canvas.addEventListener("wheel", event => {
    event.preventDefault();
    zoom = clamp(zoom * Math.exp(-event.deltaY * .001), .57, 2.6);
    rerender();
  }, { passive: false });
  viewport.canvas.addEventListener("keydown", event => {
    const changes = { ArrowLeft: [-16, 0], ArrowRight: [16, 0], ArrowUp: [0, -16], ArrowDown: [0, 16] };
    if (!(event.key in changes)) return;
    event.preventDefault();
    moveCamera(...changes[event.key]);
  });
  new ResizeObserver(rerender).observe($("viewport"));
}
refreshSliders();
rerender();
