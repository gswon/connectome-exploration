// Render experiment poses with the same fly assets and arena treatments as the interactive arena.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { loadCuticleDetail } from './fly-appearance.js';
import { blenderOutput, createBlenderFly, loadArenaDetail, loadBlenderFly } from './fly-blender.js';

function canvasTexture(width, height, draw) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  // CPU-backed, so the pattern survives a lost GPU process and can be uploaded again.
  draw(canvas.getContext('2d', { willReadFrequently: true }));
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function buildArena(scene) {
  const radius = 6;
  const checker = canvasTexture(64, 64, ctx => {
    for (let x = 0; x < 2; x++) for (let y = 0; y < 2; y++) {
      ctx.fillStyle = (x + y) % 2 ? '#9c907a' : '#6f6554';
      ctx.fillRect(x * 32, y * 32, 32, 32);
    }
  });
  checker.wrapS = checker.wrapT = THREE.RepeatWrapping;
  checker.repeat.setScalar((radius + .1) * 2 / .8);
  const floor = new THREE.Mesh(new THREE.CircleGeometry(radius + .1, 96),
    new THREE.MeshStandardMaterial({ map: checker, roughness: .95 }));
  floor.receiveShadow = true;
  const stripe = canvasTexture(1024, 8, ctx => {
    for (let i = 0; i < 24; i++) {
      ctx.fillStyle = i % 2 ? '#c9c9cf' : '#2a2a2e';
      ctx.fillRect(i * 1024 / 24, 0, Math.ceil(1024 / 24), 8);
    }
  });
  const wall = new THREE.Mesh(new THREE.CylinderGeometry(radius + .05, radius + .05, 1.8, 96, 1, true),
    new THREE.MeshStandardMaterial({ map: stripe, side: THREE.BackSide, roughness: .9 }));
  wall.rotation.x = Math.PI / 2;
  wall.position.z = .9;
  scene.add(floor, wall);
}

// Two lab views share one decoded fly asset.
const assets = new Map();
function loadAssets(base) {
  if (!assets.has(base)) {
    assets.set(base, Promise.all([
      loadBlenderFly(base), loadCuticleDetail(base + 'body/cuticle_detail.png'),
      loadArenaDetail(base), blenderOutput(base),
    ]));
  }
  return assets.get(base);
}

export async function createArena(canvas, base, { view = [.43, -.52, .26] } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.NoToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#0b0e14');
  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  scene.environment = pmrem.fromScene(room, .04).texture;
  scene.environmentIntensity = .24;
  room.dispose();
  pmrem.dispose();
  buildArena(scene);
  scene.add(new THREE.HemisphereLight('#f4f2ed', '#514432', .22));
  const sun = new THREE.DirectionalLight('#fff1da', 2.7);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.bias = -.00002;
  sun.shadow.normalBias = .0003;
  Object.assign(sun.shadow.camera, { left: -.8, right: .8, top: .8, bottom: -.8, near: .1, far: 20 });
  const rim = new THREE.DirectionalLight('#f9e5c4', .65);
  rim.position.set(-3, -2, 3);
  scene.add(sun, sun.target, rim);

  const camera = new THREE.PerspectiveCamera(40, 1, .005, 100);
  camera.up.set(0, 0, 1);
  const orbit = new OrbitControls(camera, canvas);
  orbit.minDistance = .19;
  orbit.maxDistance = 13;
  const head = new THREE.Vector3();
  let active = false;
  const resize = () => {
    const { width, height } = canvas.getBoundingClientRect();
    if (!(width && height)) return;
    renderer.setSize(width, height, false);
    composer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (active) composer.render();
  };
  const [mesh, detail, levels, output] = await loadAssets(base);
  const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType }));
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(output);
  const appearance = createBlenderFly(mesh, detail, levels);
  const fly = appearance.instantiate('m');
  fly.setDetail(240);
  scene.add(fly.group);
  const threat = new THREE.Mesh(new THREE.SphereGeometry(.35, 24, 16), new THREE.MeshStandardMaterial({ color: '#1b1514' }));
  const target = new THREE.Mesh(new THREE.RingGeometry(.075, .10, 40), new THREE.MeshBasicMaterial({ color: '#eda661' }));
  scene.add(threat, target);
  const render = () => { if (active) composer.render(); };
  orbit.addEventListener('change', render);
  const reset = () => {
    orbit.target.copy(head);
    camera.position.copy(head).add(new THREE.Vector3(...view));
    orbit.update();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();

  const updaters = [];
  return {
    reset,
    scene,
    render,
    /** Run fn(frame) before each render, to place extra objects. */
    addUpdater: fn => updaters.push(fn),
    /** Another articulated fly, posed through its bodies map. */
    createFly(sex = 'f') {
      const other = appearance.instantiate(sex);
      other.setDetail(100); // medium tier: a static decoy needs no macro detail
      scene.add(other.group);
      return other;
    },
    draw(frame) {
      if (!frame.bodies) return;
      for (const [name, [x, y, z, w, qx, qy, qz]] of Object.entries(frame.bodies)) {
        const body = fly.bodies[name];
        if (!body) continue;
        body.position.set(x, y, z);
        body.quaternion.set(qx, qy, qz, w).normalize();
        body.updateMatrix();
      }
      const offset = new THREE.Vector3(...frame.center).sub(head);
      head.set(...frame.center);
      if (!active) { active = true; reset(); }
      else {
        camera.position.add(offset);
        orbit.target.add(offset);
      }
      sun.position.copy(head).add(new THREE.Vector3(3, 2, 8));
      sun.target.position.copy(head);
      threat.visible = !!frame.marker && frame.cue === 'loom';
      target.visible = !!frame.marker && frame.cue !== 'loom';
      if (threat.visible) threat.position.set(...frame.marker);
      if (target.visible) target.position.set(frame.marker[0], frame.marker[1], .003);
      for (const update of updaters) update(frame);
      composer.render();
    },
  };
}
