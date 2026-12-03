// Unified WebGPU Compute Backend for Fast-SDF-AO:
// - Native WGSL storage-buffer Dual-Child Quantized SAH Contact BVH2 + 1-Lipschitz empty-sphere skip
// - 8x8 Workgroup Shared-Memory 2x2 Occlusion-Point Reuse (Jin et al. 2026)
// - SHaRC World-Space Spatial Hash Cache (262,144 atomic slots caching AO + Multi-Bounce GI, LRU eviction, converged-cell skip)
// - WGSL Compute GPU 64x64x40 Radiance Grid Relight + 2-Bounce Propagation + Floating Emissive Orb
// - Real-Time Glossy / Rough SDF Specular Reflections (GGX BVH2 -> SDF -> radVol + direct Emissive Orb hit)
// - Live In-Browser WebGPU Compute Exact-BVH SDF Baker (pack2x16float -> r16float 3D texture)

import { bakeSDFOnGPU } from './webgpu-bake.js';
import {
  computeTightVoxelAABB,
  computeTightBrickAABBs,
  buildTightBrickBVH,
  parseBrickMap,
  buildBrickBVHFromMap,
  shouldUseBrickBVH,
  BRICK_BVH_WGSL,
} from './sdf-bricks.js';
import { REFL_TRACE_WGSL, REFL_FILTER_WGSL } from './webgpu-refl.js';
import { TRACE_WGSL, RSM_WGSL } from './webgpu-trace.js';

export {
  bakeSDFOnGPU,
  computeTightVoxelAABB,
  computeTightBrickAABBs,
  buildTightBrickBVH,
  parseBrickMap,
  buildBrickBVHFromMap,
  shouldUseBrickBVH,
  BRICK_BVH_WGSL,
};

export const WEBGPU_QUALITY_PRESETS = {
  very_low:  { label: 'Very Low (Mobile)',  rays: 1, maxSamples: 32,  denoisePasses: 1, giSteps: 8,  giMaxDist: 8.5,  shadowSteps: 24, multiBounce: false, reflEnabled: false, reflChecker: true,  reflUseBvh: false, reflSteps: 12, reflRoughCut: 0.24 },
  low:       { label: 'Low (Performance)',  rays: 1, maxSamples: 48,  denoisePasses: 1, giSteps: 10, giMaxDist: 8.5,  shadowSteps: 28, multiBounce: false, reflEnabled: true,  reflChecker: true,  reflUseBvh: false, reflSteps: 14, reflRoughCut: 0.28 },
  medium:    { label: 'Medium (Balanced)',  rays: 1, maxSamples: 64,  denoisePasses: 2, giSteps: 12, giMaxDist: 8.5,  shadowSteps: 36, multiBounce: true,  reflEnabled: true,  reflChecker: true,  reflUseBvh: true,  reflSteps: 18, reflRoughCut: 0.38 },
  high:      { label: 'High (Default)',     rays: 2, maxSamples: 128, denoisePasses: 3, giSteps: 14, giMaxDist: 8.5,  shadowSteps: 44, multiBounce: true,  reflEnabled: true,  reflChecker: true,  reflUseBvh: true,  reflSteps: 22, reflRoughCut: 0.45 },
  very_high: { label: 'Very High',          rays: 3, maxSamples: 160, denoisePasses: 3, giSteps: 16, giMaxDist: 8.5,  shadowSteps: 52, multiBounce: true,  reflEnabled: true,  reflChecker: false, reflUseBvh: true,  reflSteps: 26, reflRoughCut: 0.55 },
  ultra:     { label: 'Ultra (Reference)',  rays: 4, maxSamples: 224, denoisePasses: 3, giSteps: 20, giMaxDist: 8.5, shadowSteps: 64, multiBounce: true,  reflEnabled: true,  reflChecker: false, reflUseBvh: true,  reflSteps: 32, reflRoughCut: 0.65 },
};

// Sun depth map (hard, exact sun visibility at bounce hits) and reflective shadow map (pool of
// equal-flux virtual point lights for the importance-sampled sun bounce).
const SHADOW_RES = 2048;
const RSM_RES = 256;
const RIS_CANDIDATES = 8;
const MARCH_MAX_ITER = 48;

const HASH_SLOTS = 262144; // 2^18 entries x 28 B = 7.0 MiB
const HASH_MASK = HASH_SLOTS - 1;
const RAD_DIMS = [64, 64, 40];
const RAD_SCALE = 3.5;

const GBUFFER_WGSL = /* wgsl */`
struct CamU {
  viewProj: mat4x4<f32>,
  view: mat4x4<f32>,
  dynPosRad: array<vec4<f32>, 4>,
  dynColRough: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> cam: CamU;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nor: vec3<f32>,
  @location(2) colRough: vec4<f32>,
};
struct DynVIn {
  @location(0) pos: vec3<f32>,
};
struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNor: vec3<f32>,
  @location(2) colRough: vec4<f32>,
  @location(3) viewZ: f32,
};
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let wp = vec4<f32>(v.pos, 1.0);
  o.clip = cam.viewProj * wp;
  o.wPos = v.pos;
  o.wNor = v.nor;
  o.colRough = v.colRough;
  o.viewZ = -(cam.view * wp).z;
  return o;
}
@vertex fn vsDyn(v: DynVIn, @builtin(instance_index) inst: u32) -> VOut {
  var o: VOut;
  let pr = cam.dynPosRad[inst];
  let cr = cam.dynColRough[inst];
  let wpos = pr.xyz + v.pos * pr.w;
  let wp = vec4<f32>(wpos, 1.0);
  o.clip = cam.viewProj * wp;
  o.wPos = wpos;
  o.wNor = normalize(v.pos);
  o.colRough = cr;
  o.viewZ = -(cam.view * wp).z;
  return o;
}
struct GOut {
  @location(0) posDepth: vec4<f32>,
  @location(1) normal: vec4<f32>,
  @location(2) albedo: vec4<f32>,
};
@fragment fn fs(i: VOut) -> GOut {
  var o: GOut;
  o.posDepth = vec4<f32>(i.wPos, i.viewZ);
  let isMetal = select(0.0, 1.0, i.colRough.a < 0.0);
  o.normal = vec4<f32>(normalize(i.wNor), 1.0 + isMetal);
  o.albedo = vec4<f32>(i.colRough.rgb, abs(i.colRough.a));
  return o;
}
`;

const RELIGHT_WGSL = /* wgsl */`
struct RelightU {
  sdfMin: vec4<f32>,
  sdfInvSpan: vec4<f32>,
  sunDir: vec4<f32>,      // xyz=dir, w=radScale
  emissivePos: vec4<f32>, // xyz=pos, w=radius
  emissiveCol: vec4<f32>, // rgb=color, w=bounceWeight
  dims: vec4<u32>,        // xyz=radDims, w=pass(0=direct,1=bounce)
};
@group(0) @binding(0) var<uniform> u: RelightU;
@group(0) @binding(1) var sdfTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var albedoVol: texture_3d<f32>;
@group(0) @binding(4) var normalVol: texture_3d<f32>;
@group(0) @binding(5) var prevRadVol: texture_3d<f32>;
@group(0) @binding(6) var outRadVol: texture_storage_3d<rgba8unorm, write>;

fn sampleSDF(p: vec3<f32>) -> f32 {
  let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
  if (any(uv < vec3<f32>(0.0)) || any(uv > vec3<f32>(1.0))) { return 1e4; }
  return textureSampleLevel(sdfTex, linSamp, uv, 0.0).r;
}

fn voxelCenter(c: vec3<i32>) -> vec3<f32> {
  let uv = (vec3<f32>(c) + 0.5) / vec3<f32>(u.dims.xyz);
  return u.sdfMin.xyz + uv / u.sdfInvSpan.xyz;
}

fn decodeDilOffset(codeF: f32) -> vec3<i32> {
  let code = i32(round(codeF * 255.0));
  if (code <= 0 || code > 27) { return vec3<i32>(0); }
  let c = code - 1;
  return vec3<i32>((c % 3) - 1, ((c / 3) % 3) - 1, (c / 9) - 1);
}

fn sdfSunSh(p: vec3<f32>, n: vec3<f32>, sDir: vec3<f32>) -> f32 {
  let ro = p + n * 0.06 + sDir * 0.04;
  var t = 0.04;
  var res = 1.0;
  for (var s = 0u; s < 20u; s++) {
    let d = sampleSDF(ro + sDir * t);
    if (d > 100.0) { break; }
    if (d < 0.012) { return 0.0; }
    res = min(res, 8.0 * d / t);
    t += max(d * 0.85, 0.06);
    if (t > 9.0) { break; }
  }
  return clamp(res, 0.0, 1.0);
}

fn sdfPtSh(p: vec3<f32>, n: vec3<f32>, lp: vec3<f32>, rLim: f32) -> f32 {
  let toL = lp - p;
  let dist = length(toL);
  if (dist < rLim + 0.04) { return 1.0; }
  let lDir = toL / dist;
  let ro = p + n * 0.05 + lDir * 0.03;
  var t = 0.03;
  let tMax = dist - rLim - 0.03;
  var res = 1.0;
  for (var s = 0u; s < 16u; s++) {
    let d = sampleSDF(ro + lDir * t);
    if (d < 0.01) { return 0.0; }
    res = min(res, 6.0 * d / t);
    t += max(d * 0.85, 0.05);
    if (t > tMax) { break; }
  }
  return clamp(res, 0.0, 1.0);
}

@compute @workgroup_size(4, 4, 4)
fn relightDirect(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= u.dims.xyz)) { return; }
  let coord = vec3<i32>(gid);
  let alb = textureLoad(albedoVol, coord, 0);
  let norEnc = textureLoad(normalVol, coord, 0);
  let p = voxelCenter(coord);

  // Inject floating emissive orb directly into open-air voxels overlapping orb sphere
  let eCol = u.emissiveCol.rgb;
  let hasOrb = dot(eCol, eCol) > 1e-4;
  if (hasOrb) {
    let distOrb = length(p - u.emissivePos.xyz);
    if (distOrb < u.emissivePos.w + 0.14) {
      let fall = smoothstep(u.emissivePos.w + 0.14, u.emissivePos.w * 0.5, distOrb);
      let enc = clamp((eCol * 2.2 * fall) / u.sunDir.w, vec3<f32>(0.0), vec3<f32>(1.0));
      textureStore(outRadVol, coord, vec4<f32>(enc, 1.0));
      return;
    }
  }

  var srcCoord = coord;
  var occupied = alb.a > 0.5;
  if (!occupied) {
    let off = decodeDilOffset(norEnc.a);
    if (any(off != vec3<i32>(0))) {
      srcCoord = clamp(coord + off, vec3<i32>(0), vec3<i32>(u.dims.xyz) - 1);
      occupied = true;
    }
  }
  if (!occupied) {
    textureStore(outRadVol, coord, vec4<f32>(0.0));
    return;
  }

  let sAlb = textureLoad(albedoVol, srcCoord, 0).rgb;
  let sNor = normalize(textureLoad(normalVol, srcCoord, 0).xyz * 2.0 - 1.0);
  let sp = voxelCenter(srcCoord);
  let sDir = normalize(u.sunDir.xyz);
  let ndl = max(0.0, dot(sNor, sDir));
  var sunSh = 0.0;
  if (ndl > 0.001) { sunSh = sdfSunSh(sp, sNor, sDir); }
  let skyF = 0.42 + 0.32 * max(0.0, sNor.z);
  var rad = sAlb * (vec3<f32>(3.10, 2.90, 2.55) * ndl * sunSh + vec3<f32>(0.56, 0.64, 0.76) * skyF);

  if (hasOrb) {
    let toO = u.emissivePos.xyz - sp;
    let d2 = dot(toO, toO);
    let dist = sqrt(d2);
    let lDir = toO / max(dist, 1e-4);
    let ndlO = max(0.0, dot(sNor, lDir));
    if (ndlO > 0.001 && dist < 7.0) {
      let att = 1.0 / (0.32 + d2);
      let oSh = sdfPtSh(sp, sNor, u.emissivePos.xyz, u.emissivePos.w);
      rad += sAlb * eCol * (2.8 * att * ndlO * oSh);
    }
  }

  let enc = clamp(rad / u.sunDir.w, vec3<f32>(0.0), vec3<f32>(1.0));
  textureStore(outRadVol, coord, vec4<f32>(enc, 1.0));
}

@compute @workgroup_size(4, 4, 4)
fn relightBounce(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= u.dims.xyz)) { return; }
  let coord = vec3<i32>(gid);
  let base = textureLoad(prevRadVol, coord, 0);
  if (base.a < 0.5) {
    textureStore(outRadVol, coord, vec4<f32>(0.0));
    return;
  }
  let alb0 = textureLoad(albedoVol, coord, 0);
  let nor0 = textureLoad(normalVol, coord, 0);
  var srcCoord = coord;
  if (alb0.a < 0.5) {
    let off = decodeDilOffset(nor0.a);
    srcCoord = clamp(coord + off, vec3<i32>(0), vec3<i32>(u.dims.xyz) - 1);
  }
  let sAlb = textureLoad(albedoVol, srcCoord, 0).rgb;
  let n = normalize(textureLoad(normalVol, srcCoord, 0).xyz * 2.0 - 1.0);
  let sp = voxelCenter(srcCoord);

  let ax = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.9);
  let tVec = normalize(cross(n, ax));
  let bVec = cross(n, tVec);
  let dirs = array<vec3<f32>, 6>(
    n,
    normalize(n * 0.55 + tVec * 0.835),
    normalize(n * 0.55 - tVec * 0.835),
    normalize(n * 0.55 + bVec * 0.835),
    normalize(n * 0.55 - bVec * 0.835),
    normalize(n * 0.8 + (tVec + bVec) * 0.42)
  );
  var ind = vec3<f32>(0.0);
  for (var i = 0u; i < 6u; i++) {
    let w = dirs[i];
    var dist = 0.25;
    for (var k = 0u; k < 6u; k++) {
      let q = sp + w * dist;
      let d = sampleSDF(q);
      if (d > 100.0) { break; }
      if (d < 0.08) {
        let uv = (q - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
        if (all(uv >= vec3<f32>(0.0)) && all(uv <= vec3<f32>(1.0))) {
          ind += textureSampleLevel(prevRadVol, linSamp, uv, 0.0).rgb * u.sunDir.w;
        }
        break;
      }
      dist += max(d * 0.9, 0.22);
      if (dist > 5.0) { break; }
    }
  }
  let direct = base.rgb * u.sunDir.w;
  let total = direct + sAlb * (ind * (u.emissiveCol.w / 6.0));
  let enc = clamp(total / u.sunDir.w, vec3<f32>(0.0), vec3<f32>(1.0));
  textureStore(outRadVol, coord, vec4<f32>(enc, 1.0));
}
`;

const HASH_DECAY_WGSL = /* wgsl */`
struct HashEntry {
  key: atomic<u32>,
  aoSum: atomic<u32>,
  giR: atomic<u32>,
  giG: atomic<u32>,
  giB: atomic<u32>,
  count: atomic<u32>,
  lastFrame: atomic<u32>,
};
struct DecayU {
  params: vec4<u32>, // x=slots, y=frame, z=decayShift(0=none,1=soft), w=clearAll
};
@group(0) @binding(0) var<uniform> u: DecayU;
@group(0) @binding(1) var<storage, read_write> hashTable: array<HashEntry>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= u.params.x) { return; }
  if (u.params.w != 0u) {
    atomicStore(&hashTable[idx].key, 0u);
    atomicStore(&hashTable[idx].aoSum, 0u);
    atomicStore(&hashTable[idx].giR, 0u);
    atomicStore(&hashTable[idx].giG, 0u);
    atomicStore(&hashTable[idx].giB, 0u);
    atomicStore(&hashTable[idx].count, 0u);
    atomicStore(&hashTable[idx].lastFrame, 0u);
    return;
  }
  let k = atomicLoad(&hashTable[idx].key);
  if (k == 0u) { return; }
  let cnt = atomicLoad(&hashTable[idx].count);
  let age = atomicLoad(&hashTable[idx].lastFrame);
  if (u.params.y > age + 240u) {
    atomicStore(&hashTable[idx].key, 0u);
    atomicStore(&hashTable[idx].count, 0u);
    return;
  }
  // Soft lighting-change decay: keep ~75% weight capped at 6 samples so moving sun/orb
  // updates smoothly with zero black flash and zero flicker.
  if (u.params.z != 0u && cnt > 6u) {
    let targetCnt = 6u;
    let aoOld = atomicLoad(&hashTable[idx].aoSum);
    let rOld = atomicLoad(&hashTable[idx].giR);
    let gOld = atomicLoad(&hashTable[idx].giG);
    let bOld = atomicLoad(&hashTable[idx].giB);
    atomicStore(&hashTable[idx].aoSum, (aoOld * targetCnt) / cnt);
    atomicStore(&hashTable[idx].giR, (rOld * targetCnt) / cnt);
    atomicStore(&hashTable[idx].giG, (gOld * targetCnt) / cnt);
    atomicStore(&hashTable[idx].giB, (bOld * targetCnt) / cnt);
    atomicStore(&hashTable[idx].count, targetCnt);
  }
}
`;

const TEMPORAL_WGSL = /* wgsl */`
struct TempU {
  prevViewProj: mat4x4<f32>,
  params: vec4<f32>, // x=W, y=H, z=alpha(0.06..0.14), w=validPrev(0/1)
};
@group(0) @binding(0) var<uniform> u: TempU;
@group(0) @binding(1) var curAOGI: texture_2d<f32>;
@group(0) @binding(2) var curPosDepth: texture_2d<f32>;
@group(0) @binding(3) var curNormal: texture_2d<f32>;
@group(0) @binding(4) var prevAOGI: texture_2d<f32>;
@group(0) @binding(5) var prevPosDepth: texture_2d<f32>;
@group(0) @binding(6) var prevNormal: texture_2d<f32>;
@group(0) @binding(7) var outAOGI: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var curMeta: texture_2d<f32>;
@group(0) @binding(9) var prevMeta: texture_2d<f32>;
@group(0) @binding(10) var outMeta: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let W = i32(u.params.x);
  let H = i32(u.params.y);
  let q = vec2<i32>(gid.xy);
  if (q.x >= W || q.y >= H) { return; }

  let cur = textureLoad(curAOGI, q, 0);
  let curM = textureLoad(curMeta, q, 0);
  let pd = textureLoad(curPosDepth, q, 0);
  let gn = textureLoad(curNormal, q, 0);
  if (pd.w <= 0.0 || gn.w < 0.5) {
    textureStore(outAOGI, q, cur);
    textureStore(outMeta, q, curM);
    return;
  }

  let p = pd.xyz;
  let n = normalize(gn.xyz);
  let planeTol = 0.0025 * pd.w + 0.012;

  // SIGMA-lite 1-SPP Penumbra-Guided Shadow Pre-Filter + REBLUR-lite 3x3 Bilateral Moments
  // Computes local 3x3 bilateral mean & std-dev for fast variance-clamped anti-lag AND
  // filters 1-SPP stochastic penumbras on frame 1 while keeping contact shadows razor sharp!
  var m1 = cur;
  var m2 = cur * cur;
  var nCnt = 1.0;
  let doShadow = curM.x >= -0.5;
  var shSum = select(vec2<f32>(0.0), curM.xy, doShadow);
  var shW = select(0.0, 1.0, doShadow);
  // Only run SIGMA penumbra filter when pixel or neighbor is near a shadow transition (skip deep shadow / full lit!)
  let inPenumbra = doShadow && ((curM.x > 0.01 && curM.x < 0.99) || (curM.y > 0.01 && curM.y < 0.99));
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let nq = q + vec2<i32>(dx, dy);
      if (nq.x < 0 || nq.y < 0 || nq.x >= W || nq.y >= H) { continue; }
      let npd = textureLoad(curPosDepth, nq, 0);
      let ngn = textureLoad(curNormal, nq, 0);
      if (npd.w <= 0.0 || ngn.w < 0.5) { continue; }
      if (dot(normalize(ngn.xyz), n) < 0.92) { continue; }
      if (abs(dot(n, npd.xyz - p)) > planeTol) { continue; }
      let nc = textureLoad(curAOGI, nq, 0);
      m1 += nc;
      m2 += nc * nc;
      nCnt += 1.0;
      if (doShadow) {
        let nm = textureLoad(curMeta, nq, 0);
        if (nm.x >= -0.5) {
          let isEdge = inPenumbra || abs(nm.x - curM.x) > 0.06 || abs(nm.y - curM.y) > 0.06;
          if (isEdge) {
            let wk = select(0.55, 0.90, dx == 0 || dy == 0);
            shSum += nm.xy * wk;
            shW += wk;
          }
        }
      }
    }
  }
  // Extra 4-tap stride-2 SIGMA penumbra ring when inside a soft shadow transition (eliminates penumbra banding!)
  if (inPenumbra) {
    let offs = array<vec2<i32>, 4>(vec2<i32>(2, 0), vec2<i32>(-2, 0), vec2<i32>(0, 2), vec2<i32>(0, -2));
    for (var oi = 0u; oi < 4u; oi++) {
      let nq = q + offs[oi];
      if (nq.x < 0 || nq.y < 0 || nq.x >= W || nq.y >= H) { continue; }
      let npd = textureLoad(curPosDepth, nq, 0);
      let ngn = textureLoad(curNormal, nq, 0);
      if (npd.w <= 0.0 || ngn.w < 0.5) { continue; }
      if (dot(normalize(ngn.xyz), n) < 0.92) { continue; }
      if (abs(dot(n, npd.xyz - p)) > planeTol * 2.0) { continue; }
      let nm = textureLoad(curMeta, nq, 0);
      if (nm.x >= -0.5) {
        shSum += nm.xy * 0.45;
        shW += 0.45;
      }
    }
  }
  let mu = m1 / nCnt;
  let sigma = sqrt(max(m2 / nCnt - mu * mu, vec4<f32>(0.0)));
  let sigmaSh = select(curM.xy, shSum / max(shW, 1e-4), doShadow && shW > 1.0);

  if (u.params.w < 0.5) {
    let fireflyClamped = clamp(cur, mu - sigma * 1.5, mu + sigma * 1.5);
    textureStore(outAOGI, q, mix(fireflyClamped, mu, 0.65));
    textureStore(outMeta, q, vec4<f32>(max(sigmaSh, vec2<f32>(0.0)), curM.zw));
    return;
  }

  let clip = u.prevViewProj * vec4<f32>(p, 1.0);
  if (clip.w <= 0.0) {
    textureStore(outAOGI, q, mix(cur, mu, 0.45));
    textureStore(outMeta, q, vec4<f32>(max(sigmaSh, vec2<f32>(0.0)), curM.zw));
    return;
  }
  let ndc = clip.xy / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let res = vec2<f32>(u.params.xy);
  var f = uv * res - 0.5;
  // Snap to texel center when camera is still to avoid recursive bilinear blur
  f = select(f, round(f), abs(f - round(f)) < vec2<f32>(0.02));
  let i0 = vec2<i32>(floor(f));
  let fw = f - floor(f);

  var acc = vec4<f32>(0.0);
  var mAcc = vec2<f32>(0.0);
  var wSum = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2<i32>(k & 1, k >> 1);
    let pq = i0 + o;
    let bw = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
    if (bw < 1e-4 || pq.x < 0 || pq.y < 0 || pq.x >= W || pq.y >= H) { continue; }
    let ppd = textureLoad(prevPosDepth, pq, 0);
    let pgn = textureLoad(prevNormal, pq, 0);
    if (ppd.w <= 0.0 || pgn.w < 0.5) { continue; }
    if (dot(normalize(pgn.xyz), n) < 0.9) { continue; }
    if (abs(dot(n, ppd.xyz - p)) > planeTol) { continue; }
    acc += textureLoad(prevAOGI, pq, 0) * bw;
    mAcc += textureLoad(prevMeta, pq, 0).xy * bw;
    wSum += bw;
  }

  if (wSum > 0.01) {
    var prev = acc / wSum;
    let prevSh = mAcc / wSum;
    // REBLUR-lite soft neighborhood variance clamping: instant anti-lag for moving orb/sun
    // while keeping 1-SPP static frames rock-solid (generous 2.4-sigma box + soft pull)
    let boxMin = mu - sigma * vec4<f32>(3.0, 3.0, 3.0, 3.2) - vec4<f32>(0.06, 0.06, 0.06, 0.04);
    let boxMax = mu + sigma * vec4<f32>(3.0, 3.0, 3.0, 3.2) + vec4<f32>(0.06, 0.06, 0.06, 0.04);
    let clampedPrev = clamp(prev, boxMin, boxMax);
    prev = mix(prev, clampedPrev, 0.22);
    textureStore(outAOGI, q, mix(prev, cur, u.params.z));
    // Reuse converged static shadow directly when curM.x < 0 (shadow trace skipped!)
    let shAlpha = max(u.params.z, 0.16);
    let smoothSh = select(mix(prevSh, sigmaSh, shAlpha), prevSh, !doShadow);
    textureStore(outMeta, q, vec4<f32>(smoothSh, curM.zw));
  } else {
    // Disoccluded pixel: initialize with bilateral 3x3 mean for instant 1-SPP noise suppression!
    textureStore(outAOGI, q, mix(cur, mu, 0.55));
    textureStore(outMeta, q, vec4<f32>(max(sigmaSh, vec2<f32>(0.0)), curM.zw));
  }
}
`;

const DENOISE_WGSL = /* wgsl */`
struct DenoiseU {
  params: vec4<u32>, // x=W, y=H, z=stepSize, w=filterAO(0/1)
};
@group(0) @binding(0) var<uniform> u: DenoiseU;
@group(0) @binding(1) var srcAOGI: texture_2d<f32>;
@group(0) @binding(2) var gPosDepth: texture_2d<f32>;
@group(0) @binding(3) var gNormal: texture_2d<f32>;
@group(0) @binding(4) var metaTex: texture_2d<f32>;
@group(0) @binding(5) var dstAOGI: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let W = i32(u.params.x);
  let H = i32(u.params.y);
  let q = vec2<i32>(gid.xy);
  if (q.x >= W || q.y >= H) { return; }

  let pdC = textureLoad(gPosDepth, q, 0);
  let gnC = textureLoad(gNormal, q, 0);
  let cC = textureLoad(srcAOGI, q, 0);
  if (pdC.w <= 0.0 || gnC.w < 0.5) {
    textureStore(dstAOGI, q, cC);
    return;
  }

  let pC = pdC.xyz;
  let nC = normalize(gnC.xyz);
  let metaC = textureLoad(metaTex, q, 0);
  // REBLUR-lite hit-distance-guided kernel: tight contact hits stay sharp, far bounces filter smoothly
  // without luma edge-rejection (which would preserve noisy 1-SPP fireflies as moving splotches!)
  let hitScale = clamp(sqrt(metaC.z) * 1.35, 0.5, 1.0);
  let stepS = max(1, i32(round(f32(u.params.z) * hitScale)));
  let planeTol = (0.0025 * pdC.w + 0.01) * f32(stepS);

  var giSum = cC.rgb;
  var aoSum = cC.a;
  var wSum = 1.0;

  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let p = q + vec2<i32>(dx, dy) * stepS;
      if (p.x < 0 || p.y < 0 || p.x >= W || p.y >= H) { continue; }
      let pdP = textureLoad(gPosDepth, p, 0);
      let gnP = textureLoad(gNormal, p, 0);
      if (pdP.w <= 0.0 || gnP.w < 0.5) { continue; }
      let nP = normalize(gnP.xyz);
      if (dot(nP, nC) < 0.9) { continue; }
      if (abs(dot(nC, pdP.xyz - pC)) > planeTol) { continue; }
      let cP = textureLoad(srcAOGI, p, 0);
      let wK = select(0.25, 0.5, dx == 0 || dy == 0);
      giSum += cP.rgb * wK;
      aoSum += cP.a * wK;
      wSum += wK;
    }
  }
  let outAO = select(cC.a, aoSum / wSum, u.params.w != 0u);
  textureStore(dstAOGI, q, vec4<f32>(giSum / wSum, outAO));
}
`;

const COMPOSITE_WGSL = /* wgsl */`
struct CompU {
  viewProj: mat4x4<f32>,
  eye: vec4<f32>,
  sunDir: vec4<f32>,      // xyz=sunDir, w=useGI(0/1)
  emissivePos: vec4<f32>, // xyz=pos, w=radius
  emissiveCol: vec4<f32>, // rgb=col, w=viewMode(0=shaded,1=aoMask,2=giOnly,3=hashCache,4=reflOnly)
  screen: vec4<f32>,      // x=W, y=H, z=aoW, w=aoH
  sdfMin: vec4<f32>,      // xyz=sdfMin, w=radScale
  sdfInvSpan: vec4<f32>,  // xyz=sdfInvSpan, w=useReflections(0/1)
  dynPosRad: array<vec4<f32>, 4>,
  dynColRough: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> u: CompU;
@group(0) @binding(1) var aoGITex: texture_2d<f32>;
@group(0) @binding(2) var gPosDepth: texture_2d<f32>;
@group(0) @binding(3) var gNormal: texture_2d<f32>;
@group(0) @binding(4) var metaTex: texture_2d<f32>;
@group(0) @binding(5) var reflTex: texture_2d<f32>;
@group(0) @binding(6) var sdfTex: texture_3d<f32>;
@group(0) @binding(7) var radVol: texture_3d<f32>;
@group(0) @binding(8) var gAlbedoRough: texture_2d<f32>;
@group(0) @binding(9) var linSamp: sampler;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nor: vec3<f32>,
  @location(2) colRough: vec4<f32>,
};
struct DynVIn {
  @location(0) pos: vec3<f32>,
};
struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNor: vec3<f32>,
  @location(2) colRough: vec4<f32>,
};
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  o.clip = u.viewProj * vec4<f32>(v.pos, 1.0);
  o.wPos = v.pos;
  o.wNor = v.nor;
  o.colRough = v.colRough;
  return o;
}
@vertex fn vsDyn(v: DynVIn, @builtin(instance_index) inst: u32) -> VOut {
  var o: VOut;
  let pr = u.dynPosRad[inst];
  let cr = u.dynColRough[inst];
  let wpos = pr.xyz + v.pos * pr.w;
  o.clip = u.viewProj * vec4<f32>(wpos, 1.0);
  o.wPos = wpos;
  o.wNor = normalize(v.pos);
  o.colRough = cr;
  return o;
}

fn multiBounceAO(ao: f32, alb: vec3<f32>) -> vec3<f32> {
  let a = 2.0404 * alb - 0.3324;
  let b = -4.7951 * alb + 0.6417;
  let c = 2.7552 * alb + 0.6903;
  return max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
}

fn acesToneMap(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
  let lo = 12.92 * c;
  let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(lo, hi, c >= vec3<f32>(0.0031308));
}

fn ignComp(q: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715))));
}

fn compSampleSDF(p: vec3<f32>) -> f32 {
  let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
  var d = 1e4;
  if (all(uv >= vec3<f32>(0.0)) && all(uv <= vec3<f32>(1.0))) {
    d = textureSampleLevel(sdfTex, linSamp, uv, 0.0).r;
  }
  if (u.dynPosRad[0].w > 0.0) {
    for (var i = 0u; i < 4u; i++) {
      let pr = u.dynPosRad[i];
      if (pr.w > 0.0) {
        d = min(d, length(p - pr.xyz) - pr.w);
      }
    }
  }
  return d;
}

fn compSampleRad(p: vec3<f32>) -> vec3<f32> {
  let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
  if (any(uv < vec3<f32>(0.0)) || any(uv > vec3<f32>(1.0))) { return vec3<f32>(0.0); }
  return textureSampleLevel(radVol, linSamp, uv, 0.0).rgb * u.sdfMin.w;
}

// Full-resolution 1280x720 exact mirror chrome trace (runs ONLY on mirror pixels: <1.5% of screen!)
// Zero half-res stair-stepping, zero temporal smear, pixel-sharp G-buffer + 360-deg radVol fallback.
fn traceMirrorFullRes(p: vec3<f32>, n: vec3<f32>, V: vec3<f32>) -> vec3<f32> {
  let R = reflect(-V, n);
  let ro = p + n * 0.032 + R * 0.02;
  var hitDist = 10.5;
  var hitAny = false;
  var orbT = 1e9;
  if (dot(u.emissiveCol.rgb, u.emissiveCol.rgb) > 1e-4) {
    let oc = ro - u.emissivePos.xyz;
    let b = dot(oc, R);
    let c = dot(oc, oc) - u.emissivePos.w * u.emissivePos.w;
    let disc = b * b - c;
    if (disc >= 0.0) {
      let t0 = -b - sqrt(disc);
      if (t0 > 0.02 && t0 < hitDist) { orbT = t0; }
    }
  }
  var s = 0.04;
  for (var k = 0u; k < 44u; k++) {
    if (s >= orbT) { break; }
    let d = compSampleSDF(ro + R * s);
    if (d > 100.0) { break; }
    let hitEps = select(0.015, 0.004, k < 2u);
    if (d < hitEps) {
      hitAny = true;
      hitDist = max(0.04, s + d * 0.5);
      break;
    }
    s += max(d * 0.85, 0.025);
    if (s > 10.5) { break; }
  }
  if (orbT < hitDist) { return u.emissiveCol.rgb * 1.9; }
  if (!hitAny) {
    let skyT = clamp(R.z * 0.5 + 0.5, 0.0, 1.0);
    let sDir = normalize(u.sunDir.xyz);
    let sunDisc = pow(max(dot(R, sDir), 0.0), 36.0) * vec3<f32>(3.2, 2.9, 2.4);
    let keyBox = pow(max(dot(R, normalize(vec3<f32>(0.55, -0.62, 0.56))), 0.0), 10.0) * vec3<f32>(1.35, 1.28, 1.18);
    let rimBox = pow(max(dot(R, normalize(vec3<f32>(-0.72, -0.35, 0.58))), 0.0), 8.0) * vec3<f32>(0.75, 0.92, 1.15);
    let softBox = smoothstep(0.35, 0.92, R.z) * vec3<f32>(0.55, 0.62, 0.72);
    return mix(vec3<f32>(0.22, 0.24, 0.28), vec3<f32>(0.62, 0.72, 0.88), skyT) + sunDisc + keyBox + rimBox + softBox;
  }
  let hitP = ro + R * hitDist;
  if (u.dynPosRad[0].w > 0.0) {
    for (var i = 0u; i < 4u; i++) {
      let pr = u.dynPosRad[i];
      if (pr.w > 0.0 && abs(length(hitP - pr.xyz) - pr.w) < 0.05) {
        let hn = normalize(hitP - pr.xyz);
        let sDir = normalize(u.sunDir.xyz);
        let sun = max(0.0, dot(hn, sDir));
        let skyT = clamp(hn.z * 0.5 + 0.5, 0.0, 1.0);
        return u.dynColRough[i].rgb * (vec3<f32>(2.25, 2.10, 1.85) * sun + mix(vec3<f32>(0.25, 0.23, 0.21), vec3<f32>(0.68, 0.79, 0.96), skyT) * 0.45);
      }
    }
  }
  let clip = u.viewProj * vec4<f32>(hitP, 1.0);
  if (clip.w > 0.1) {
    let ndc = clip.xy / clip.w;
    if (abs(ndc.x) < 0.995 && abs(ndc.y) < 0.995) {
      let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
      let iq = clamp(vec2<i32>(uv * u.screen.zw), vec2<i32>(0), vec2<i32>(u.screen.zw) - 1);
      let gpd = textureLoad(gPosDepth, iq, 0);
      let gnr = textureLoad(gNormal, iq, 0);
      if (gpd.w > 0.0 && gnr.w > 0.5 && length(gpd.xyz - hitP) < 0.14) {
        let hn = normalize(gnr.xyz);
        if (dot(hn, -R) > 0.02) {
          let halb = textureLoad(gAlbedoRough, iq, 0).rgb;
          let ag = textureLoad(aoGITex, iq, 0);
          let mt = textureLoad(metaTex, iq, 0);
          let sDir = normalize(u.sunDir.xyz);
          let sun = max(0.0, dot(hn, sDir)) * clamp(mt.x, 0.0, 1.0);
          var col = halb * (vec3<f32>(2.25, 2.10, 1.85) * sun + max(ag.rgb, vec3<f32>(0.0)) + vec3<f32>(0.08, 0.09, 0.11) * clamp(ag.a, 0.0, 1.0));
          if (dot(u.emissiveCol.rgb, u.emissiveCol.rgb) > 1e-4) {
            let toO = u.emissivePos.xyz - hitP;
            let d2 = dot(toO, toO);
            let dist = sqrt(d2);
            let ndlO = max(0.0, dot(hn, toO / max(dist, 1e-4)));
            if (ndlO > 0.001 && dist < 7.5) {
              col += halb * u.emissiveCol.rgb * (2.6 * ndlO * clamp(mt.y, 0.0, 1.0) / (0.28 + d2));
            }
          }
          return max(col, vec3<f32>(0.0));
        }
      }
    }
  }
  return compSampleRad(hitP);
}

@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
  let p = i.wPos;
  let n = normalize(i.wNor);
  let alb = i.colRough.rgb;
  let isMetal = select(0.0, 1.0, i.colRough.a < 0.0);
  let rough = clamp(abs(i.colRough.a), 0.03, 1.0);
  let aoRes = u.screen.zw;
  let f = i.clip.xy * (aoRes / u.screen.xy) - 0.5;
  let i0 = vec2<i32>(floor(f));
  let fw = f - floor(f);
  let maxI = vec2<i32>(aoRes) - 1;

  let viewDepth = length(p - u.eye.xyz);
  let planeTol = 0.0025 * viewDepth + 0.01;

  var agSum = vec4<f32>(0.0);
  var mSum = vec4<f32>(0.0);
  var rSum = vec4<f32>(0.0);
  var wSum = 0.0;
  var bestAG = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var bestM = vec4<f32>(1.0, 1.0, 1.0, 0.0);
  var bestR = vec4<f32>(0.0);
  var bestScore = 1e9;

  for (var k = 0; k < 4; k++) {
    let o = vec2<i32>(k & 1, k >> 1);
    let q = clamp(i0 + o, vec2<i32>(0), maxI);
    let bw = select(1.0 - fw.x, fw.x, o.x == 1) * select(1.0 - fw.y, fw.y, o.y == 1);
    let pd = textureLoad(gPosDepth, q, 0);
    let gn = textureLoad(gNormal, q, 0);
    if (pd.w <= 0.0 || gn.w < 0.5) { continue; }
    let nQ = normalize(gn.xyz);
    let dn = dot(nQ, n);
    let pDist = abs(dot(n, pd.xyz - p));
    let ag = textureLoad(aoGITex, q, 0);
    let mt = textureLoad(metaTex, q, 0);
    let rf = textureLoad(reflTex, q, 0);
    let score = pDist + (1.0 - max(dn, 0.0)) * 0.5;
    if (score < bestScore) { bestScore = score; bestAG = ag; bestM = mt; bestR = rf; }
    if (dn >= 0.88 && pDist <= planeTol) {
      agSum += ag * bw;
      mSum += mt * bw;
      rSum += rf * bw;
      wSum += bw;
    }
  }
  let ag = select(bestAG, agSum / wSum, wSum > 0.01);
  let mt = select(bestM, mSum / wSum, wSum > 0.01);
  let rf = select(bestR, rSum / wSum, wSum > 0.01);
  let gi = ag.rgb;
  let ao = clamp(ag.a, 0.0, 1.0);
  let sunSh = mt.x;
  let orbSh = mt.y;
  let hashHit = mt.w;

  let V = normalize(u.eye.xyz - p);
  let NoV = max(dot(n, V), 1e-3);
  var reflRGB = rf.rgb;
  if (u.sdfInvSpan.w > 0.5 && isMetal > 0.5 && rough <= 0.08) {
    reflRGB = traceMirrorFullRes(p, n, V);
  }

  let mode = i32(round(u.emissiveCol.w));
  if (mode == 1) { return vec4<f32>(vec3<f32>(ao), 1.0); }
  if (mode == 2) { return vec4<f32>(linearToSrgb(acesToneMap(gi * 1.15)), 1.0); }
  if (mode == 3) {
    let dbg = mix(vec3<f32>(0.90, 0.20, 0.65), vec3<f32>(0.12, 0.85, 0.52), hashHit);
    return vec4<f32>(linearToSrgb(dbg * (0.35 + 0.65 * ao)), 1.0);
  }
  if (mode == 4) {
    return vec4<f32>(linearToSrgb(acesToneMap(reflRGB * 1.1)), 1.0);
  }

  let sDir = normalize(u.sunDir.xyz);
  let sun = max(0.0, dot(n, sDir));
  if (u.sunDir.w < 0.5) {
    // Archive / AO-only shading
    let col = alb * (0.26 * sun + 0.74 * ao);
    return vec4<f32>(pow(max(col, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)), 1.0);
  }

  // PBR + Multi-Bounce GI + Real-Time Glossy SDF Reflections + Chrome Conductor + Dynamic Emissive Orb
  let mbAO = multiBounceAO(ao, alb);
  let skyCol = vec3<f32>(0.68, 0.79, 0.96);
  let gndCol = vec3<f32>(0.30, 0.27, 0.24);
  let ambEnv = mix(gndCol, skyCol, n.z * 0.5 + 0.5);
  let diffWeight = 1.0 - isMetal;
  var color = alb * diffWeight * (vec3<f32>(2.25, 2.10, 1.85) * sun * sunSh + gi + ambEnv * mbAO * 0.16);

  // Fresnel + GTSO specular occlusion glossy reflection blend (conductor F0 = albedo for chrome)
  if (rough < 0.72 || isMetal > 0.5) {
    let F0 = mix(vec3<f32>(0.04), alb, isMetal);
    let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - NoV, 5.0);
    let specOcc = clamp(pow(NoV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    let reflFade = mix(smoothstep(0.72, 0.12, rough) * 1.35, 1.05, isMetal);
    color += reflRGB * F * (specOcc * reflFade);

    // Crisp GGX direct sun specular highlight on smooth/rough chrome & glossy dielectric
    if (sun > 0.001) {
      let H = normalize(V + sDir);
      let NoH = max(dot(n, H), 0.0);
      let a = max(rough * rough, 0.004);
      let a2 = a * a;
      let dn = NoH * NoH * (a2 - 1.0) + 1.0;
      let D = a2 / (3.14159265 * dn * dn + 1e-5);
      let specSun = min(D * 0.22, 6.0) * sun * sunSh * specOcc;
      color += vec3<f32>(2.25, 2.10, 1.85) * F * specSun;
    }
  }

  if (dot(u.emissiveCol.rgb, u.emissiveCol.rgb) > 1e-4) {
    let toO = u.emissivePos.xyz - p;
    let d2 = dot(toO, toO);
    let dist = sqrt(d2);
    let lDir = toO / max(dist, 1e-4);
    let ndlO = max(0.0, dot(n, lDir));
    if (ndlO > 0.001 && dist < 7.5) {
      let att = 1.0 / (0.28 + d2);
      color += alb * diffWeight * u.emissiveCol.rgb * (2.6 * att * ndlO * orbSh);
    }
  }
  // Spatio-temporal triangular-PDF IGN dithering eliminates 8-bit swapchain banding on smooth walls
  let fOff = vec2<f32>(f32(u32(u.eye.w) & 63u)) * vec2<f32>(5.588238, 11.17647);
  let triDither = (ignComp(i.clip.xy + fOff) + ignComp(i.clip.xy + fOff + vec2<f32>(17.0, 31.0)) - 1.0) * (1.25 / 255.0);
  let srgb = linearToSrgb(acesToneMap(color * 0.88)) + triDither;
  return vec4<f32>(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

const ORB_WGSL = /* wgsl */`
struct OrbU {
  viewProj: mat4x4<f32>,
  posRad: vec4<f32>, // xyz=pos, w=radius
  col: vec4<f32>,    // rgb=emissiveColor
};
@group(0) @binding(0) var<uniform> u: OrbU;

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) nor: vec3<f32>,
};
@vertex fn vs(@location(0) p: vec3<f32>) -> VOut {
  var o: VOut;
  let wp = u.posRad.xyz + p * u.posRad.w;
  o.clip = u.viewProj * vec4<f32>(wp, 1.0);
  o.nor = p;
  return o;
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
  let glow = u.col.rgb * 1.1 + vec3<f32>(0.45);
  let mapped = clamp((glow * (2.51 * glow + 0.03)) / (glow * (2.43 * glow + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
  let lo = 12.92 * mapped;
  let hi = 1.055 * pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
  return vec4<f32>(select(lo, hi, mapped >= vec3<f32>(0.0031308)), 1.0);
}
`;

function makeUnitSphereMesh(uSegs = 20, vSegs = 14) {
  const pos = [], idx = [];
  for (let j = 0; j <= vSegs; j++) {
    const phi = (j / vSegs) * Math.PI;
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let i = 0; i <= uSegs; i++) {
      const th = (i / uSegs) * Math.PI * 2;
      pos.push(sp * Math.cos(th), sp * Math.sin(th), cp);
    }
  }
  const stride = uSegs + 1;
  for (let j = 0; j < vSegs; j++) {
    for (let i = 0; i < uSegs; i++) {
      const a = j * stride + i, b = a + 1, c = a + stride, d = c + 1;
      if (j > 0) idx.push(a, c, b);
      if (j < vSegs - 1) idx.push(b, c, d);
    }
  }
  return { pos: new Float32Array(pos), idx: new Uint32Array(idx) };
}

// Minimal CPU triangle splatting into 64x64x40 albedo + normal (with 1-voxel dilation offset code in normal.a)
function buildStaticVoxelAttributes(positions, normals, colors, indices, sdfMin, sdfSpan, dims = RAD_DIMS) {
  const [nx, ny, nz] = dims;
  const total = nx * ny * nz;
  const accR = new Float32Array(total), accG = new Float32Array(total), accB = new Float32Array(total);
  const accNX = new Float32Array(total), accNY = new Float32Array(total), accNZ = new Float32Array(total);
  const accW = new Float32Array(total);
  const [minX, minY, minZ] = sdfMin;
  const [spanX, spanY, spanZ] = sdfSpan;
  const vxS = nx / spanX, vyS = ny / spanY, vzS = nz / spanZ;
  const stepDist = Math.min(spanX / nx, spanY / ny, spanZ / nz) * 0.82;
  const nTris = indices ? indices.length / 3 : positions.length / 9;

  for (let t = 0; t < nTris; t++) {
    const ia = indices ? indices[t * 3] : t * 3;
    const ib = indices ? indices[t * 3 + 1] : t * 3 + 1;
    const ic = indices ? indices[t * 3 + 2] : t * 3 + 2;
    const x0 = positions[ia * 3], y0 = positions[ia * 3 + 1], z0 = positions[ia * 3 + 2];
    const x1 = positions[ib * 3], y1 = positions[ib * 3 + 1], z1 = positions[ib * 3 + 2];
    const x2 = positions[ic * 3], y2 = positions[ic * 3 + 1], z2 = positions[ic * 3 + 2];
    const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
    const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
    const fnx = e1y * e2z - e1z * e2y, fny = e1z * e2x - e1x * e2z, fnz = e1x * e2y - e1y * e2x;
    const area2 = Math.hypot(fnx, fny, fnz);
    if (area2 < 1e-9) continue;
    const invA2 = 1 / area2;
    const unx = fnx * invA2, uny = fny * invA2, unz = fnz * invA2;
    const cr = (colors[ia * 3] + colors[ib * 3] + colors[ic * 3]) / 3;
    const cg = (colors[ia * 3 + 1] + colors[ib * 3 + 1] + colors[ic * 3 + 1]) / 3;
    const cb = (colors[ia * 3 + 2] + colors[ib * 3 + 2] + colors[ic * 3 + 2]) / 3;
    const maxEdge = Math.max(Math.hypot(e1x, e1y, e1z), Math.hypot(e2x, e2y, e2z), Math.hypot(x2 - x1, y2 - y1, z2 - z1));
    const steps = Math.max(1, Math.min(32, Math.ceil(maxEdge / stepDist)));
    const wPer = (0.5 * area2) / ((steps + 1) * (steps + 2) * 0.5);
    for (let u = 0; u <= steps; u++) {
      const fu = u / steps;
      for (let v = 0; v <= steps - u; v++) {
        const fv = v / steps;
        const px = x0 + e1x * fu + e2x * fv;
        const py = y0 + e1y * fu + e2y * fv;
        const pz = z0 + e1z * fu + e2z * fv;
        const ix = Math.floor((px - minX) * vxS);
        const iy = Math.floor((py - minY) * vyS);
        const iz = Math.floor((pz - minZ) * vzS);
        if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue;
        const id = (iz * ny + iy) * nx + ix;
        accR[id] += cr * wPer; accG[id] += cg * wPer; accB[id] += cb * wPer;
        accNX[id] += unx * wPer; accNY[id] += uny * wPer; accNZ[id] += unz * wPer;
        accW[id] += wPer;
      }
    }
  }

  const albedoU8 = new Uint8Array(total * 4);
  const normalU8 = new Uint8Array(total * 4);
  for (let i = 0; i < total; i++) {
    const w = accW[i];
    if (w > 0) {
      const inv = 1 / w;
      albedoU8[i * 4]     = Math.min(255, Math.round(accR[i] * inv * 255));
      albedoU8[i * 4 + 1] = Math.min(255, Math.round(accG[i] * inv * 255));
      albedoU8[i * 4 + 2] = Math.min(255, Math.round(accB[i] * inv * 255));
      albedoU8[i * 4 + 3] = 255;
      const l = Math.hypot(accNX[i], accNY[i], accNZ[i]) || 1;
      normalU8[i * 4]     = Math.round((accNX[i] / l * 0.5 + 0.5) * 255);
      normalU8[i * 4 + 1] = Math.round((accNY[i] / l * 0.5 + 0.5) * 255);
      normalU8[i * 4 + 2] = Math.round((accNZ[i] / l * 0.5 + 0.5) * 255);
      normalU8[i * 4 + 3] = 0;
    }
  }
  // 1-voxel normal-aware dilation code into unoccupied neighbor cells
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const id = (z * ny + y) * nx + x;
        if (accW[id] > 0) continue;
        let bestScore = -1e9, bestCode = 0;
        for (let dz = -1; dz <= 1; dz++) {
          const nz0 = z + dz; if (nz0 < 0 || nz0 >= nz) continue;
          for (let dy = -1; dy <= 1; dy++) {
            const ny0 = y + dy; if (ny0 < 0 || ny0 >= ny) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx0 = x + dx; if (nx0 < 0 || nx0 >= nx) continue;
              if (dx === 0 && dy === 0 && dz === 0) continue;
              const nid = (nz0 * ny + ny0) * nx + nx0;
              if (accW[nid] <= 0) continue;
              const l = Math.hypot(accNX[nid], accNY[nid], accNZ[nid]) || 1;
              const dotDir = -(accNX[nid] * dx + accNY[nid] * dy + accNZ[nid] * dz) / (l * Math.hypot(dx, dy, dz));
              const score = dotDir * 2.0 - (Math.abs(dx) + Math.abs(dy) + Math.abs(dz)) * 0.15;
              if (score > bestScore) {
                bestScore = score;
                bestCode = (dz + 1) * 9 + (dy + 1) * 3 + (dx + 1) + 1;
              }
            }
          }
        }
        normalU8[id * 4 + 3] = bestCode;
      }
    }
  }
  return { albedoU8, normalU8, dims };
}

function lookAtMat4(eye, target, up) {
  const fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  const zx = -fx / fl, zy = -fy / fl, zz = -fz / fl;
  let rx = up[1] * zz - up[2] * zy, ry = up[2] * zx - up[0] * zz, rz = up[0] * zy - up[1] * zx;
  const rl = Math.hypot(rx, ry, rz) || 1;
  rx /= rl; ry /= rl; rz /= rl;
  const ux = zy * rz - zz * ry, uy = zz * rx - zx * rz, uz = zx * ry - zy * rx;
  return new Float32Array([
    rx, ux, zx, 0,
    ry, uy, zy, 0,
    rz, uz, zz, 0,
    -(rx * eye[0] + ry * eye[1] + rz * eye[2]),
    -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function perspectiveMat4(fovDeg, aspect, near, far) {
  const f = 1 / Math.tan((fovDeg * Math.PI) / 360);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ]);
}

function mulMat4(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

export class WebGPUFastSDFAO {
  constructor(device, context, format, { width = 1280, height = 720, hasTimestamp = false } = {}) {
    this.device = device;
    this.context = context;
    this.format = format;
    this.width = width;
    this.height = height;
    this.aoW = Math.round(width * 0.5);
    this.aoH = Math.round(height * 0.5);
    this.hasTimestamp = hasTimestamp;
    this.quality = 'high';
    this.useGI = true;
    this.useHash = true;
    this.reuseEnabled = true;
    this.useReflections = true;
    this.viewMode = 0; // 0=shaded, 1=aoMask, 2=giOnly, 3=hashCache, 4=reflectionsOnly
    this.frame = 0;
    this.sunDir = [0.35, -0.25, 0.90];
    this.emissivePos = [1.2, 1.0, 1.8];
    this.emissiveCol = [0, 0, 0];
    this.emissiveRadius = 0.20;
    this.dynObjects = []; // Up to 4 dynamic spheres: [{ pos:[x,y,z], radius, color:[r,g,b], roughness }]
    this._relightTick = 0;
    this.lastGpuMs = 0;
    this.lastSkipPct = 0;
    this.sceneRes = null;
    this._initPipelines();
    this._initSharedTargets();
  }

  static async create(canvas, opts = {}) {
    if (!navigator.gpu) throw Error('WebGPU is not supported in this browser.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw Error('No WebGPU adapter available.');
    const hasTimestamp = adapter.features.has('timestamp-query');
    const device = await adapter.requestDevice({
      requiredFeatures: hasTimestamp ? ['timestamp-query'] : [],
    });
    const context = canvas.getContext('webgpu');
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });
    const inst = new WebGPUFastSDFAO(device, context, format, {
      width: canvas.width,
      height: canvas.height,
      hasTimestamp,
      ...opts,
    });
    inst.adapterInfo = adapter.info || {};
    return inst;
  }

  _initPipelines() {
    const d = this.device;
    // pos(3) nor(3) colRough(4) giAlbedo(3): giAlbedo is the diffuse-bounce albedo (it can differ from
    // the shaded colour, e.g. a chrome override keeps the mesh's own diffuse albedo for bounce light).
    const vLayout = {
      arrayStride: 52,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x4' },
      ],
    };
    const rsmVLayout = {
      arrayStride: 52,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 40, format: 'float32x3' },
      ],
    };

    const gMod = d.createShaderModule({ code: GBUFFER_WGSL });
    const dynVLayout = { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] };
    this.gPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: gMod, entryPoint: 'vs', buffers: [vLayout] },
      fragment: {
        module: gMod,
        entryPoint: 'fs',
        targets: [{ format: 'rgba32float' }, { format: 'rgba16float' }, { format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.dynGPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: gMod, entryPoint: 'vsDyn', buffers: [dynVLayout] },
      fragment: {
        module: gMod,
        entryPoint: 'fs',
        targets: [{ format: 'rgba32float' }, { format: 'rgba16float' }, { format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    const rsmMod = d.createShaderModule({ code: RSM_WGSL });
    const rsmDepth = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' };
    const rsmTargets = [{ format: 'rgba8unorm' }, { format: 'rgba16float' }];
    this.shadowPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: rsmMod, entryPoint: 'vs', buffers: [rsmVLayout] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: rsmDepth,
    });
    this.shadowDynPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: rsmMod, entryPoint: 'vsDyn', buffers: [dynVLayout] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: rsmDepth,
    });
    this.rsmPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: rsmMod, entryPoint: 'vs', buffers: [rsmVLayout] },
      fragment: { module: rsmMod, entryPoint: 'fs', targets: rsmTargets },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: rsmDepth,
    });
    this.rsmDynPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: rsmMod, entryPoint: 'vsDyn', buffers: [dynVLayout] },
      fragment: { module: rsmMod, entryPoint: 'fs', targets: rsmTargets },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: rsmDepth,
    });

    const relMod = d.createShaderModule({ code: RELIGHT_WGSL });
    this.relightDirectPipe = d.createComputePipeline({ layout: 'auto', compute: { module: relMod, entryPoint: 'relightDirect' } });
    this.relightBouncePipe = d.createComputePipeline({ layout: 'auto', compute: { module: relMod, entryPoint: 'relightBounce' } });

    const decMod = d.createShaderModule({ code: HASH_DECAY_WGSL });
    this.hashDecayPipe = d.createComputePipeline({ layout: 'auto', compute: { module: decMod, entryPoint: 'main' } });

    const trMod = d.createShaderModule({ code: TRACE_WGSL });
    this.tracePipe = d.createComputePipeline({ layout: 'auto', compute: { module: trMod, entryPoint: 'main' } });

    const tmpMod = d.createShaderModule({ code: TEMPORAL_WGSL });
    this.tempPipe = d.createComputePipeline({ layout: 'auto', compute: { module: tmpMod, entryPoint: 'main' } });

    const dnMod = d.createShaderModule({ code: DENOISE_WGSL });
    this.denoisePipe = d.createComputePipeline({ layout: 'auto', compute: { module: dnMod, entryPoint: 'main' } });

    const rTrMod = d.createShaderModule({ code: REFL_TRACE_WGSL });
    this.reflTracePipe = d.createComputePipeline({ layout: 'auto', compute: { module: rTrMod, entryPoint: 'main' } });

    const rFlMod = d.createShaderModule({ code: REFL_FILTER_WGSL });
    this.reflFiltPipe = d.createComputePipeline({ layout: 'auto', compute: { module: rFlMod, entryPoint: 'main' } });

    const cpMod = d.createShaderModule({ code: COMPOSITE_WGSL });
    this.compPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: cpMod, entryPoint: 'vs', buffers: [vLayout] },
      fragment: { module: cpMod, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.dynCompPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: cpMod, entryPoint: 'vsDyn', buffers: [dynVLayout] },
      fragment: { module: cpMod, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    const orbMod = d.createShaderModule({ code: ORB_WGSL });
    this.orbPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: orbMod, entryPoint: 'vs', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
      fragment: { module: orbMod, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const sph = makeUnitSphereMesh(20, 14);
    this.orbVB = d.createBuffer({ size: sph.pos.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.orbVB, 0, sph.pos);
    this.orbIB = d.createBuffer({ size: sph.idx.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.orbIB, 0, sph.idx);
    this.orbIdxCount = sph.idx.length;
    this.orbUBuf = d.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.orbBG = d.createBindGroup({ layout: this.orbPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.orbUBuf } }] });

    this.linSamp = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
    this.shadowSamp = d.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  }

  _initSharedTargets() {
    const d = this.device;
    const mkTex = (w, h, format, usage) => d.createTexture({ size: [w, h, 1], format, usage });
    const rw = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    const rt = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;

    this.gPosDepth = [mkTex(this.aoW, this.aoH, 'rgba32float', rt), mkTex(this.aoW, this.aoH, 'rgba32float', rt)];
    this.gNormal   = [mkTex(this.aoW, this.aoH, 'rgba16float', rt), mkTex(this.aoW, this.aoH, 'rgba16float', rt)];
    this.gAlbedo   = mkTex(this.aoW, this.aoH, 'rgba8unorm', rt);
    this.gDepth    = mkTex(this.aoW, this.aoH, 'depth24plus', GPUTextureUsage.RENDER_ATTACHMENT);
    this.fullDepth = mkTex(this.width, this.height, 'depth24plus', GPUTextureUsage.RENDER_ATTACHMENT);

    this.rawAOGI   = mkTex(this.aoW, this.aoH, 'rgba16float', rw);
    this.histAOGI  = [mkTex(this.aoW, this.aoH, 'rgba16float', rw), mkTex(this.aoW, this.aoH, 'rgba16float', rw)];
    this.rawRefl   = mkTex(this.aoW, this.aoH, 'rgba16float', rw);
    this.histRefl  = [mkTex(this.aoW, this.aoH, 'rgba16float', rw), mkTex(this.aoW, this.aoH, 'rgba16float', rw)];
    this.denoiseA  = mkTex(this.aoW, this.aoH, 'rgba16float', rw);
    this.denoiseB  = mkTex(this.aoW, this.aoH, 'rgba16float', rw);
    this.metaTex   = mkTex(this.aoW, this.aoH, 'rgba16float', rw);
    this.histMeta  = [mkTex(this.aoW, this.aoH, 'rgba16float', rw), mkTex(this.aoW, this.aoH, 'rgba16float', rw)];
    this.pingIdx   = 0;
    this.hasPrev   = false;
    this.prevVP    = new Float32Array(16);
    this.stillFrames = 0;

    this.hashBuf = d.createBuffer({ size: HASH_SLOTS * 28, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.statsBuf = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.statsRead = d.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    this.camUBuf = d.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.relightUBuf = d.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.decayUBuf = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.traceUBuf = d.createBuffer({ size: 544, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.reflUBuf = d.createBuffer({ size: 384, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.reflFiltUBuf = d.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.tempUBuf = d.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.denoiseUBuf1 = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.denoiseUBuf2 = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.denoiseUBuf3 = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.compUBuf = d.createBuffer({ size: 304, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.shadowTex = mkTex(SHADOW_RES, SHADOW_RES, 'depth32float', rt);
    this.rsmDepthTex = mkTex(RSM_RES, RSM_RES, 'depth32float', rt);
    this.rsmAlbTex = mkTex(RSM_RES, RSM_RES, 'rgba8unorm', rt);
    this.rsmNorTex = mkTex(RSM_RES, RSM_RES, 'rgba16float', rt);
    this.rsmUBuf = d.createBuffer({ size: 208, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sun = null;         // orthographic sun frame, rebuilt by _renderSunMaps()
    this.seedShift = [0, 0]; // integer pixel shift of the per-pixel quasi-random rotation (benchmarks only)

    this.radVolA = d.createTexture({ size: RAD_DIMS, dimension: '3d', format: 'rgba8unorm', usage: rw });
    this.radVolB = d.createTexture({ size: RAD_DIMS, dimension: '3d', format: 'rgba8unorm', usage: rw });

    if (this.hasTimestamp) {
      this.tsQuery = d.createQuerySet({ type: 'timestamp', count: 2 });
      this.tsResolve = d.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.tsRead = d.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      // Per-stage profiling (gpu.profileStages = true): one timestamp pair per pass, see benchmark/profile_webgpu.py
      this.pfQuery = d.createQuerySet({ type: 'timestamp', count: 32 });
      this.pfResolve = d.createBuffer({ size: 256, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.pfRead = d.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    this._statsMapped = false;
    this._tsMapped = false;
  }

  async bakeSDF(globalBvh, opts) {
    return bakeSDFOnGPU(this.device, globalBvh, opts);
  }

  loadScene({ positions, normals, colors, giColors = null, roughness = null, indices, sdfHalf = null, sdfTex: gpuSdfTex = null, sdfDims, sdfMin, sdfSpan, bvh, contactRange = 0.24, useGI = true, brickMap = null, buildBrickBvh = false }) {
    const d = this.device;
    if (this.sceneRes) {
      this.sceneRes.vb.destroy();
      this.sceneRes.ib.destroy();
      if (this.sceneRes.ownsSdfTex) this.sceneRes.sdfTex.destroy();
      this.sceneRes.albVol.destroy();
      this.sceneRes.norVol.destroy();
      this.sceneRes.bvhNodes.destroy();
      this.sceneRes.bvhTris.destroy();
      this.sceneRes.bvhGrid.destroy();
      if (this.sceneRes.brickBvh?.nodesBuf) this.sceneRes.brickBvh.nodesBuf.destroy();
    }

    const vCount = positions.length / 3;
    const gi = giColors || colors;
    const VS = 13;
    const inter = new Float32Array(vCount * VS);
    let bLoX = Infinity, bLoY = Infinity, bLoZ = Infinity, bHiX = -Infinity, bHiY = -Infinity, bHiZ = -Infinity;
    for (let i = 0; i < vCount; i++) {
      const px = positions[i * 3], py = positions[i * 3 + 1], pz = positions[i * 3 + 2];
      const nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
      if (px < bLoX) bLoX = px; if (py < bLoY) bLoY = py; if (pz < bLoZ) bLoZ = pz;
      if (px > bHiX) bHiX = px; if (py > bHiY) bHiY = py; if (pz > bHiZ) bHiZ = pz;
      inter[i * VS]     = px;
      inter[i * VS + 1] = py;
      inter[i * VS + 2] = pz;
      inter[i * VS + 3] = nx;
      inter[i * VS + 4] = ny;
      inter[i * VS + 5] = nz;
      inter[i * VS + 6] = colors[i * 3];
      inter[i * VS + 7] = colors[i * 3 + 1];
      inter[i * VS + 8] = colors[i * 3 + 2];
      inter[i * VS + 10] = gi[i * 3];
      inter[i * VS + 11] = gi[i * 3 + 1];
      inter[i * VS + 12] = gi[i * 3 + 2];
      // Default procedural PBR roughness if caller didn't pass per-vertex roughness:
      // polished floors/pedestals/curved sculptures (0.14-0.24), matte walls (0.78).
      let r = 0.45;
      if (roughness) {
        r = roughness[i];
      } else if (pz < 0.02 && nz > 0.85) {
        r = 0.16; // polished stone/marble floor
      } else if (Math.abs(nz) < 0.15 && (Math.abs(px) > 3.2 || Math.abs(py) > 3.2)) {
        r = 0.80; // matte room walls
      } else if (pz < 2.2) {
        r = 0.22; // polished pedestal & hero sculptures
      } else {
        r = 0.55;
      }
      inter[i * VS + 9] = r;
    }
    const vb = d.createBuffer({ size: inter.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(vb, 0, inter);
    const idxArr = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
    const ib = d.createBuffer({ size: Math.ceil(idxArr.byteLength / 4) * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(ib, 0, idxArr);

    // Use GPU-baked SDF texture directly if provided, else upload FP16 3D SDF texture
    let sdfTex = gpuSdfTex;
    let ownsSdfTex = false;
    if (!sdfTex) {
      const [snx, sny, snz] = sdfDims;
      sdfTex = d.createTexture({ size: [snx, sny, snz], dimension: '3d', format: 'r16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture: sdfTex }, sdfHalf, { bytesPerRow: snx * 2, rowsPerImage: sny }, [snx, sny, snz]);
      ownsSdfTex = true;
    }

    // Build static 64x64x40 albedo + normal volumes for GPU relight
    const vox = buildStaticVoxelAttributes(positions, normals, gi, idxArr, sdfMin, sdfSpan, RAD_DIMS);
    const [rx, ry, rz] = RAD_DIMS;
    const albVol = d.createTexture({ size: RAD_DIMS, dimension: '3d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const norVol = d.createTexture({ size: RAD_DIMS, dimension: '3d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture: albVol }, vox.albedoU8, { bytesPerRow: rx * 4, rowsPerImage: ry }, RAD_DIMS);
    d.queue.writeTexture({ texture: norVol }, vox.normalU8, { bytesPerRow: rx * 4, rowsPerImage: ry }, RAD_DIMS);

    // Direct storage buffers for Dual-Child Quantized SAH Contact BVH2
    const nodeData = bvh.uniforms.contactNodes.value.image.data;
    const gridData = bvh.uniforms.contactGrid.value.image.data;
    // Leaf-ordered triangles (v0, e1, e2) with the per-triangle diffuse-bounce albedo in the three
    // unused .w slots: the tracer shades bounce hits from the exact triangle it intersected.
    const triData = new Float32Array(bvh.uniforms.contactTriangles.value.image.data);
    const order = bvh.order;
    if (order) {
      for (let r = 0; r < order.length; r++) {
        const k = order[r] * 3;
        const i0 = idxArr[k] * 3, i1 = idxArr[k + 1] * 3, i2 = idxArr[k + 2] * 3;
        triData[r * 12 + 3]  = (gi[i0] + gi[i1] + gi[i2]) / 3;
        triData[r * 12 + 7]  = (gi[i0 + 1] + gi[i1 + 1] + gi[i2 + 1]) / 3;
        triData[r * 12 + 11] = (gi[i0 + 2] + gi[i1 + 2] + gi[i2 + 2]) / 3;
      }
    }
    const mkStorage = (arr) => {
      const sz = Math.max(16, Math.ceil(arr.byteLength / 16) * 16);
      const buf = d.createBuffer({ size: sz, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(buf, 0, arr);
      return buf;
    };
    const bvhNodes = mkStorage(nodeData);
    const bvhTris  = mkStorage(triData);
    const bvhGrid  = mkStorage(gridData);

    const gridMin = bvh.uniforms.contactGridMin.value;
    const rootMin = bvh.uniforms.contactRootMin.value;
    const rootSpan = bvh.uniforms.contactRootSpan.value;

    // Optional EG 2023 'blue' tight Brick-BVH2 (from pre-baked FSTB v2 brickMap or auto-selected on large SDFs)
    let brickBvh = null;
    const wantBrickBvh = brickMap !== null || buildBrickBvh === true || (buildBrickBvh === 'auto' && sdfHalf && shouldUseBrickBVH(sdfDims, sdfSpan));
    if (wantBrickBvh) {
      const built = brickMap
        ? buildBrickBVHFromMap(brickMap)
        : buildTightBrickBVH(sdfHalf, sdfDims, sdfMin, sdfSpan, { brickSize: 4, mode: 'blue' });
      brickBvh = {
        nodesBuf: mkStorage(built.nodes),
        nodeCount: built.nodeCount,
        rootMin: built.rootMin,
        rootSpan: built.rootSpan,
        bvhBuildMs: built.bvhBuildMs,
        stats: built.stats || null,
      };
    }

    this.sceneRes = {
      vb, ib, indexCount: idxArr.length, sdfTex, ownsSdfTex, albVol, norVol, bvhNodes, bvhTris, bvhGrid, brickBvh,
      sdfMin, sdfSpan, sdfDims, contactRange,
      // Trilinear interpolation of an exact, 1-Lipschitz distance field sampled at voxel centres is
      // wrong by at most half a voxel diagonal: the tracer's safe SDF step is d - epsSafe.
      epsSafe: 0.5 * Math.hypot(sdfSpan[0] / sdfDims[0], sdfSpan[1] / sdfDims[1], sdfSpan[2] / sdfDims[2]) + 0.002,
      boundsMin: [bLoX, bLoY, bLoZ], boundsMax: [bHiX, bHiY, bHiZ],
      gridMin: [gridMin.x, gridMin.y, gridMin.z],
      gridSize: bvh.uniforms.contactGridSize.value,
      gridDims: bvh.gridDims,
      nodeCount: bvh.nodes,
      rootMin: [rootMin.x, rootMin.y, rootMin.z],
      rootSpan: [rootSpan.x, rootSpan.y, rootSpan.z],
    };
    this.useGI = useGI;
    this._rebuildBindGroups();
    this.clearHash();
    this.relight(false);
  }

  _rebuildBindGroups() {
    const d = this.device, s = this.sceneRes;
    this.gBG = d.createBindGroup({ layout: this.gPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.camUBuf } }] });
    this.dynGBG = d.createBindGroup({ layout: this.dynGPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.camUBuf } }] });
    this.relightDirectBG = d.createBindGroup({
      layout: this.relightDirectPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.relightUBuf } },
        { binding: 1, resource: s.sdfTex.createView() },
        { binding: 2, resource: this.linSamp },
        { binding: 3, resource: s.albVol.createView() },
        { binding: 4, resource: s.norVol.createView() },
        { binding: 6, resource: this.radVolA.createView() },
      ],
    });
    this.relightBounceBG = d.createBindGroup({
      layout: this.relightBouncePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.relightUBuf } },
        { binding: 1, resource: s.sdfTex.createView() },
        { binding: 2, resource: this.linSamp },
        { binding: 3, resource: s.albVol.createView() },
        { binding: 4, resource: s.norVol.createView() },
        { binding: 5, resource: this.radVolA.createView() },
        { binding: 6, resource: this.radVolB.createView() },
      ],
    });
    this.decayBG = d.createBindGroup({
      layout: this.hashDecayPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.decayUBuf } },
        { binding: 1, resource: { buffer: this.hashBuf } },
      ],
    });
    const makeTraceBG = (radView, pIdx) => d.createBindGroup({
      layout: this.tracePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.traceUBuf } },
        { binding: 1, resource: this.gPosDepth[pIdx].createView() },
        { binding: 2, resource: this.gNormal[pIdx].createView() },
        { binding: 3, resource: s.sdfTex.createView() },
        { binding: 4, resource: radView },
        { binding: 5, resource: this.linSamp },
        { binding: 6, resource: { buffer: s.bvhNodes } },
        { binding: 7, resource: { buffer: s.bvhTris } },
        { binding: 8, resource: { buffer: s.bvhGrid } },
        { binding: 9, resource: { buffer: this.hashBuf } },
        { binding: 10, resource: this.rawAOGI.createView() },
        { binding: 11, resource: this.metaTex.createView() },
        { binding: 12, resource: { buffer: this.statsBuf } },
        { binding: 13, resource: this.shadowTex.createView() },
        { binding: 14, resource: this.shadowSamp },
        { binding: 15, resource: this.rsmDepthTex.createView() },
        { binding: 16, resource: this.rsmNorTex.createView() },
        { binding: 17, resource: this.rsmAlbTex.createView() },
        { binding: 18, resource: this.radVolA.createView() },
      ],
    });
    this.rsmBG = d.createBindGroup({ layout: this.rsmPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.rsmUBuf } }] });
    this.rsmDynBG = d.createBindGroup({ layout: this.rsmDynPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.rsmUBuf } }] });
    this.shadowBG = d.createBindGroup({ layout: this.shadowPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.rsmUBuf } }] });
    this.shadowDynBG = d.createBindGroup({ layout: this.shadowDynPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.rsmUBuf } }] });
    this.traceBG1B = [makeTraceBG(this.radVolA.createView(), 0), makeTraceBG(this.radVolA.createView(), 1)];
    this.traceBG2B = [makeTraceBG(this.radVolB.createView(), 0), makeTraceBG(this.radVolB.createView(), 1)];

    const makeTempBG = (curIdx) => {
      const prevIdx = 1 - curIdx;
      return d.createBindGroup({
        layout: this.tempPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.tempUBuf } },
          { binding: 1, resource: this.rawAOGI.createView() },
          { binding: 2, resource: this.gPosDepth[curIdx].createView() },
          { binding: 3, resource: this.gNormal[curIdx].createView() },
          { binding: 4, resource: this.histAOGI[prevIdx].createView() },
          { binding: 5, resource: this.gPosDepth[prevIdx].createView() },
          { binding: 6, resource: this.gNormal[prevIdx].createView() },
          { binding: 7, resource: this.histAOGI[curIdx].createView() },
          { binding: 8, resource: this.metaTex.createView() },
          { binding: 9, resource: this.histMeta[prevIdx].createView() },
          { binding: 10, resource: this.histMeta[curIdx].createView() },
        ],
      });
    };
    this.tempBG = [makeTempBG(0), makeTempBG(1)];

    const makeDnBG = (ub, src, dst, pIdx) => d.createBindGroup({
      layout: this.denoisePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ub } },
        { binding: 1, resource: src.createView() },
        { binding: 2, resource: this.gPosDepth[pIdx].createView() },
        { binding: 3, resource: this.gNormal[pIdx].createView() },
        { binding: 4, resource: this.metaTex.createView() },
        { binding: 5, resource: dst.createView() },
      ],
    });
    this.denoiseBG1 = [makeDnBG(this.denoiseUBuf1, this.histAOGI[0], this.denoiseA, 0), makeDnBG(this.denoiseUBuf1, this.histAOGI[1], this.denoiseA, 1)];
    this.denoiseBG2 = [makeDnBG(this.denoiseUBuf2, this.denoiseA, this.denoiseB, 0), makeDnBG(this.denoiseUBuf2, this.denoiseA, this.denoiseB, 1)];
    this.denoiseBG3 = [makeDnBG(this.denoiseUBuf3, this.denoiseB, this.denoiseA, 0), makeDnBG(this.denoiseUBuf3, this.denoiseB, this.denoiseA, 1)];

    const makeReflTraceBG = (radView, pIdx) => d.createBindGroup({
      layout: this.reflTracePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.reflUBuf } },
        { binding: 1, resource: this.gPosDepth[pIdx].createView() },
        { binding: 2, resource: this.gNormal[pIdx].createView() },
        { binding: 3, resource: this.gAlbedo.createView() },
        { binding: 4, resource: s.sdfTex.createView() },
        { binding: 5, resource: radView },
        { binding: 6, resource: this.linSamp },
        { binding: 7, resource: { buffer: s.bvhNodes } },
        { binding: 8, resource: { buffer: s.bvhTris } },
        { binding: 9, resource: { buffer: s.bvhGrid } },
        { binding: 10, resource: this.histAOGI[pIdx].createView() },
        { binding: 11, resource: this.histMeta[pIdx].createView() },
        { binding: 12, resource: this.rawRefl.createView() },
      ],
    });
    this.reflTraceBG1B = [makeReflTraceBG(this.radVolA.createView(), 0), makeReflTraceBG(this.radVolA.createView(), 1)];
    this.reflTraceBG2B = [makeReflTraceBG(this.radVolB.createView(), 0), makeReflTraceBG(this.radVolB.createView(), 1)];

    const makeReflFiltBG = (curIdx) => {
      const prevIdx = 1 - curIdx;
      return d.createBindGroup({
        layout: this.reflFiltPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.reflFiltUBuf } },
          { binding: 1, resource: this.rawRefl.createView() },
          { binding: 2, resource: this.gPosDepth[curIdx].createView() },
          { binding: 3, resource: this.gNormal[curIdx].createView() },
          { binding: 4, resource: this.gAlbedo.createView() },
          { binding: 5, resource: this.histRefl[prevIdx].createView() },
          { binding: 6, resource: this.gPosDepth[prevIdx].createView() },
          { binding: 7, resource: this.gNormal[prevIdx].createView() },
          { binding: 8, resource: this.histRefl[curIdx].createView() },
        ],
      });
    };
    this.reflFiltBG = [makeReflFiltBG(0), makeReflFiltBG(1)];

    const makeCompBG = (pipe, tex, pIdx) => d.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.compUBuf } },
        { binding: 1, resource: tex.createView() },
        { binding: 2, resource: this.gPosDepth[pIdx].createView() },
        { binding: 3, resource: this.gNormal[pIdx].createView() },
        { binding: 4, resource: this.histMeta[pIdx].createView() },
        { binding: 5, resource: this.histRefl[pIdx].createView() },
        { binding: 6, resource: s.sdfTex.createView() },
        { binding: 7, resource: this.radVolB.createView() },
        { binding: 8, resource: this.gAlbedo.createView() },
        { binding: 9, resource: this.linSamp },
      ],
    });
    this.compBGHist = [makeCompBG(this.compPipe, this.histAOGI[0], 0), makeCompBG(this.compPipe, this.histAOGI[1], 1)];
    this.compBGD1   = [makeCompBG(this.compPipe, this.denoiseA, 0), makeCompBG(this.compPipe, this.denoiseA, 1)];
    this.compBGD2   = [makeCompBG(this.compPipe, this.denoiseB, 0), makeCompBG(this.compPipe, this.denoiseB, 1)];
    this.dynCompBGHist = [makeCompBG(this.dynCompPipe, this.histAOGI[0], 0), makeCompBG(this.dynCompPipe, this.histAOGI[1], 1)];
    this.dynCompBGD1   = [makeCompBG(this.dynCompPipe, this.denoiseA, 0), makeCompBG(this.dynCompPipe, this.denoiseA, 1)];
    this.dynCompBGD2   = [makeCompBG(this.dynCompPipe, this.denoiseB, 0), makeCompBG(this.dynCompPipe, this.denoiseB, 1)];
  }

  clearHash() {
    this.frame = 0;
    this.hasPrev = false;
    this.stillFrames = 0;
    this._lastCompBG = null;
    const d = this.device;
    d.queue.writeBuffer(this.decayUBuf, 0, new Uint32Array([HASH_SLOTS, 0, 0, 1]));
    const enc = d.createCommandEncoder();
    const p = enc.beginComputePass();
    p.setPipeline(this.hashDecayPipe);
    p.setBindGroup(0, this.decayBG);
    p.dispatchWorkgroups(Math.ceil(HASH_SLOTS / 256));
    p.end();
    d.queue.submit([enc.finish()]);
  }

  // Orthographic sun frame fitted to the mesh bounds (+ room for the dynamic objects).
  _sunFrame() {
    const s = this.sceneRes;
    const l = Math.hypot(this.sunDir[0], this.sunDir[1], this.sunDir[2]) || 1;
    const S = [this.sunDir[0] / l, this.sunDir[1] / l, this.sunDir[2] / l];
    const up = Math.abs(S[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
    let R = [S[1] * up[2] - S[2] * up[1], S[2] * up[0] - S[0] * up[2], S[0] * up[1] - S[1] * up[0]];
    const rl = Math.hypot(R[0], R[1], R[2]) || 1;
    R = [R[0] / rl, R[1] / rl, R[2] / rl];
    const U = [S[1] * R[2] - S[2] * R[1], S[2] * R[0] - S[0] * R[2], S[0] * R[1] - S[1] * R[0]];
    let aMin = Infinity, aMax = -Infinity, bMin = Infinity, bMax = -Infinity, dMin = Infinity, dMax = -Infinity;
    const pad = 0.6;
    for (let k = 0; k < 8; k++) {
      const x = (k & 1) ? s.boundsMax[0] + pad : s.boundsMin[0] - pad;
      const y = (k & 2) ? s.boundsMax[1] + pad : s.boundsMin[1] - pad;
      const z = (k & 4) ? s.boundsMax[2] + pad : s.boundsMin[2] - pad;
      const a = x * R[0] + y * R[1] + z * R[2];
      const b = x * U[0] + y * U[1] + z * U[2];
      const dd = -(x * S[0] + y * S[1] + z * S[2]);
      if (a < aMin) aMin = a; if (a > aMax) aMax = a;
      if (b < bMin) bMin = b; if (b > bMax) bMax = b;
      if (dd < dMin) dMin = dd; if (dd > dMax) dMax = dd;
    }
    const da = aMax - aMin, db = bMax - bMin, dz = dMax - dMin;
    // Column-major world -> sun clip (x, y in [-1, 1], z in [0, 1], depth grows along the light).
    const vp = new Float32Array([
      2 * R[0] / da, 2 * U[0] / db, -S[0] / dz, 0,
      2 * R[1] / da, 2 * U[1] / db, -S[1] / dz, 0,
      2 * R[2] / da, 2 * U[2] / db, -S[2] / dz, 0,
      -2 * aMin / da - 1, -2 * bMin / db - 1, -dMin / dz, 1,
    ]);
    return {
      S, vp,
      // world = O + U*u + V*v + D*depth for RSM uv in [0,1] (v down) and depth in [0,1]
      O: [R[0] * aMin + U[0] * bMax - S[0] * dMin, R[1] * aMin + U[1] * bMax - S[1] * dMin, R[2] * aMin + U[2] * bMax - S[2] * dMin],
      Uv: [R[0] * da, R[1] * da, R[2] * da],
      Vv: [-U[0] * db, -U[1] * db, -U[2] * db],
      Dv: [-S[0] * dz, -S[1] * dz, -S[2] * dz],
      area: da * db,
      shadowTexel: Math.max(da, db) / SHADOW_RES,
    };
  }

  // Rasterize the sun depth map (hard sun visibility) and the reflective shadow map (sun-bounce VPL pool).
  _renderSunMaps() {
    if (!this.sceneRes) return;
    const d = this.device, s = this.sceneRes;
    const sun = this._sunFrame();
    this.sun = sun;
    const dynCount = Math.min(this.dynObjects ? this.dynObjects.length : 0, 4);
    const uData = new Float32Array(52);
    uData.set(sun.vp, 0);
    uData.set([sun.S[0], sun.S[1], sun.S[2], 0], 16);
    for (let i = 0; i < dynCount; i++) {
      const o = this.dynObjects[i];
      uData.set([o.pos[0], o.pos[1], o.pos[2], o.radius], 20 + i * 4);
      uData.set([o.color[0], o.color[1], o.color[2], o.roughness], 36 + i * 4);
    }
    d.queue.writeBuffer(this.rsmUBuf, 0, uData);
    const enc = d.createCommandEncoder();
    const sp = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: this.shadowTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    sp.setPipeline(this.shadowPipe);
    sp.setBindGroup(0, this.shadowBG);
    sp.setVertexBuffer(0, s.vb);
    sp.setIndexBuffer(s.ib, 'uint32');
    sp.drawIndexed(s.indexCount);
    if (dynCount > 0) {
      sp.setPipeline(this.shadowDynPipe);
      sp.setBindGroup(0, this.shadowDynBG);
      sp.setVertexBuffer(0, this.orbVB);
      sp.setIndexBuffer(this.orbIB, 'uint32');
      sp.drawIndexed(this.orbIdxCount, dynCount);
    }
    sp.end();
    const rp = enc.beginRenderPass({
      colorAttachments: [
        { view: this.rsmAlbTex.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        { view: this.rsmNorTex.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: { view: this.rsmDepthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    rp.setPipeline(this.rsmPipe);
    rp.setBindGroup(0, this.rsmBG);
    rp.setVertexBuffer(0, s.vb);
    rp.setIndexBuffer(s.ib, 'uint32');
    rp.drawIndexed(s.indexCount);
    if (dynCount > 0) {
      rp.setPipeline(this.rsmDynPipe);
      rp.setBindGroup(0, this.rsmDynBG);
      rp.setVertexBuffer(0, this.orbVB);
      rp.setIndexBuffer(this.orbIB, 'uint32');
      rp.drawIndexed(this.orbIdxCount, dynCount);
    }
    rp.end();
    d.queue.submit([enc.finish()]);
    this._sunMapsDyn = dynCount > 0;
  }

  // The texture the composite pass sampled for the frame that was just rendered (linear GI rgb + AO a).
  get finalAOGITex() { return this._finalAOGITex || this.denoiseA; }

  relight(softDecayHash = true) {
    if (!this.sceneRes) return;
    this.stillFrames = 0;
    this._renderSunMaps();
    const d = this.device, s = this.sceneRes, q = WEBGPU_QUALITY_PRESETS[this.quality];
    const uBuf = new ArrayBuffer(96);
    const f = new Float32Array(uBuf), u = new Uint32Array(uBuf);
    f.set([s.sdfMin[0], s.sdfMin[1], s.sdfMin[2], 0], 0);
    f.set([1 / s.sdfSpan[0], 1 / s.sdfSpan[1], 1 / s.sdfSpan[2], 0], 4);
    f.set([this.sunDir[0], this.sunDir[1], this.sunDir[2], RAD_SCALE], 8);
    f.set([this.emissivePos[0], this.emissivePos[1], this.emissivePos[2], this.emissiveRadius], 12);
    f.set([this.emissiveCol[0], this.emissiveCol[1], this.emissiveCol[2], q.multiBounce ? 0.72 : 0.0], 16);
    u.set([RAD_DIMS[0], RAD_DIMS[1], RAD_DIMS[2], 0], 20);
    d.queue.writeBuffer(this.relightUBuf, 0, uBuf);

    const enc = d.createCommandEncoder();
    const p1 = enc.beginComputePass();
    p1.setPipeline(this.relightDirectPipe);
    p1.setBindGroup(0, this.relightDirectBG);
    p1.dispatchWorkgroups(RAD_DIMS[0] / 4, RAD_DIMS[1] / 4, RAD_DIMS[2] / 4);
    const runBounce = q.multiBounce && (!softDecayHash || ((this._relightTick++ & 1) === 0));
    if (runBounce) {
      p1.setPipeline(this.relightBouncePipe);
      p1.setBindGroup(0, this.relightBounceBG);
      p1.dispatchWorkgroups(RAD_DIMS[0] / 4, RAD_DIMS[1] / 4, RAD_DIMS[2] / 4);
    }
    if (softDecayHash) {
      d.queue.writeBuffer(this.decayUBuf, 0, new Uint32Array([HASH_SLOTS, this.frame, 1, 0]));
      p1.setPipeline(this.hashDecayPipe);
      p1.setBindGroup(0, this.decayBG);
      p1.dispatchWorkgroups(Math.ceil(HASH_SLOTS / 256));
    }
    p1.end();
    d.queue.submit([enc.finish()]);
  }

  setQuality(tier) {
    if (!WEBGPU_QUALITY_PRESETS[tier]) return;
    this.quality = tier;
    this.useReflections = WEBGPU_QUALITY_PRESETS[tier].reflEnabled;
    this.stillFrames = 0;
    this.relight(false);
  }

  render(eye, target, { fovDeg = 37, up = [0, 0, 1] } = {}) {
    if (!this.sceneRes) return;
    const d = this.device, s = this.sceneRes, q = WEBGPU_QUALITY_PRESETS[this.quality];
    const view = lookAtMat4(eye, target, up);
    const proj = perspectiveMat4(fovDeg, this.width / this.height, 0.1, 100);
    const vp = mulMat4(proj, view);

    let camSame = this.hasPrev;
    if (camSame) {
      for (let i = 0; i < 16; i++) {
        if (Math.abs(vp[i] - this.prevVP[i]) > 1e-5) { camSame = false; break; }
      }
    }
    const hasDyn = this.dynObjects && this.dynObjects.length > 0;
    const dynCount = hasDyn ? Math.min(this.dynObjects.length, 4) : 0;
    const dynPR = new Float32Array(16);
    const dynCR = new Float32Array(16);
    for (let i = 0; i < dynCount; i++) {
      const o = this.dynObjects[i];
      dynPR.set([o.pos[0], o.pos[1], o.pos[2], o.radius], i * 4);
      dynCR.set([o.color[0], o.color[1], o.color[2], o.roughness], i * 4);
    }

    const hasOrb = (this.emissiveCol[0] + this.emissiveCol[1] + this.emissiveCol[2]) > 1e-3;
    this.stillFrames = (camSame && !hasDyn && !hasOrb) ? (this.stillFrames + 1) : 0;
    const traceShadows = !camSame || hasDyn || hasOrb || this.stillFrames < 28;
    const traceRefl = this.useGI && this.useReflections && (!camSame || hasDyn || hasOrb || this.stillFrames < 46);
    const effShadowSteps = (!camSame || hasDyn) ? Math.min(q.shadowSteps, 32) : q.shadowSteps;
    const effDenoisePasses = (!camSame || hasDyn) ? Math.min(q.denoisePasses, 2) : q.denoisePasses;

    const camData = new Float32Array(64);
    camData.set(vp, 0);
    camData.set(view, 16);
    camData.set(dynPR, 32);
    camData.set(dynCR, 48);
    d.queue.writeBuffer(this.camUBuf, 0, camData);

    // Dynamic objects cast sun shadows and bounce sun light: keep the sun maps in step with them.
    if (hasDyn || this._sunMapsDyn || !this.sun) this._renderSunMaps();
    const sun = this.sun;

    const tBuf = new ArrayBuffer(544);
    const tf = new Float32Array(tBuf), tu = new Uint32Array(tBuf);
    tf.set(vp, 0);
    tf.set([s.sdfMin[0], s.sdfMin[1], s.sdfMin[2], this.seedShift[0]], 16);
    tf.set([1 / s.sdfSpan[0], 1 / s.sdfSpan[1], 1 / s.sdfSpan[2], this.seedShift[1]], 20);
    tf.set([s.gridMin[0], s.gridMin[1], s.gridMin[2], s.gridSize], 24);
    tf.set([s.gridDims[0], s.gridDims[1], s.gridDims[2], s.contactRange], 28);
    tf.set([this.sunDir[0], this.sunDir[1], this.sunDir[2], RAD_SCALE], 32);
    tf.set([this.emissivePos[0], this.emissivePos[1], this.emissivePos[2], this.emissiveRadius], 36);
    tf.set([this.emissiveCol[0], this.emissiveCol[1], this.emissiveCol[2], q.giMaxDist], 40);
    tf.set([this.aoW, this.aoH, this.frame, 0.0005], 44);
    tu.set([q.rays, q.maxSamples, this.useGI ? 1 : 0, (this.useHash && !hasDyn && !hasOrb) ? 1 : 0], 48);
    const extraFlags = (traceShadows ? 2 : 0) | (q.multiBounce ? 4 : 0) | (hasDyn ? 8 : 0);
    tu.set([effShadowSteps, HASH_MASK, extraFlags, s.nodeCount], 52);
    tf.set([s.rootMin[0], s.rootMin[1], s.rootMin[2], 0], 56);
    tf.set([s.rootSpan[0], s.rootSpan[1], s.rootSpan[2], 0], 60);
    tf.set(dynPR, 64);
    tf.set(dynCR, 80);
    tf.set(sun.vp, 96);
    tf.set([sun.O[0], sun.O[1], sun.O[2], 0], 112);
    tf.set([sun.Uv[0], sun.Uv[1], sun.Uv[2], 0], 116);
    tf.set([sun.Vv[0], sun.Vv[1], sun.Vv[2], 0], 120);
    tf.set([sun.Dv[0], sun.Dv[1], sun.Dv[2], 0], 124);
    tf.set([sun.area, RSM_RES, sun.shadowTexel, s.epsSafe], 128);
    tu.set([q.risCandidates ?? RIS_CANDIDATES, q.lightSamples ?? 1, MARCH_MAX_ITER, 0], 132);
    d.queue.writeBuffer(this.traceUBuf, 0, tBuf);

    const rBuf = new ArrayBuffer(384);
    const rf = new Float32Array(rBuf), ru = new Uint32Array(rBuf);
    rf.set(vp, 0);
    rf.set([s.sdfMin[0], s.sdfMin[1], s.sdfMin[2], 0], 16);
    rf.set([1 / s.sdfSpan[0], 1 / s.sdfSpan[1], 1 / s.sdfSpan[2], 0], 20);
    rf.set([s.gridMin[0], s.gridMin[1], s.gridMin[2], s.gridSize], 24);
    rf.set([s.gridDims[0], s.gridDims[1], s.gridDims[2], s.contactRange], 28);
    rf.set([eye[0], eye[1], eye[2], this.frame], 32);
    rf.set([this.sunDir[0], this.sunDir[1], this.sunDir[2], 0], 36);
    rf.set([this.emissivePos[0], this.emissivePos[1], this.emissivePos[2], this.emissiveRadius], 40);
    rf.set([this.emissiveCol[0], this.emissiveCol[1], this.emissiveCol[2], RAD_SCALE], 44);
    rf.set([this.aoW, this.aoH, q.reflRoughCut, 10.0], 48);
    rf.set([s.rootMin[0], s.rootMin[1], s.rootMin[2], 0], 52);
    rf.set([s.rootSpan[0], s.rootSpan[1], s.rootSpan[2], 0], 56);
    const reflFlags = (q.reflChecker ? 1 : 0) | (q.reflUseBvh ? 2 : 0) | (hasDyn ? 4 : 0);
    ru.set([s.nodeCount, (this.useGI && this.useReflections) ? 1 : 0, reflFlags, q.reflSteps], 60);
    rf.set(dynPR, 64);
    rf.set(dynCR, 80);
    d.queue.writeBuffer(this.reflUBuf, 0, rBuf);

    const rfData = new Float32Array(24);
    rfData.set(this.prevVP, 0);
    rfData.set([this.aoW, this.aoH, this.frame < 4 ? (1 / (this.frame + 1)) : 0.12, this.hasPrev ? 1 : 0], 16);
    rfData.set([eye[0], eye[1], eye[2], 1], 20);
    d.queue.writeBuffer(this.reflFiltUBuf, 0, rfData);

    const curIdx = this.pingIdx;
    const tempData = new Float32Array(20);
    tempData.set(this.prevVP, 0);
    // Smooth hybrid EMA: 0.08 keeps moving orb/sun & orbiting camera completely flicker-free
    // while SHaRC world hash gives instant converged starting values on camera cuts.
    const alpha = this.frame < 4 ? (1 / (this.frame + 1)) : 0.08;
    tempData.set([this.aoW, this.aoH, alpha, this.hasPrev ? 1 : 0], 16);
    d.queue.writeBuffer(this.tempUBuf, 0, tempData);

    d.queue.writeBuffer(this.denoiseUBuf1, 0, new Uint32Array([this.aoW, this.aoH, 1, 1]));
    d.queue.writeBuffer(this.denoiseUBuf2, 0, new Uint32Array([this.aoW, this.aoH, 2, 0]));
    d.queue.writeBuffer(this.denoiseUBuf3, 0, new Uint32Array([this.aoW, this.aoH, 4, 0]));

    const cBuf = new Float32Array(76);
    cBuf.set(vp, 0);
    cBuf.set([eye[0], eye[1], eye[2], this.frame], 16);
    cBuf.set([this.sunDir[0], this.sunDir[1], this.sunDir[2], this.useGI ? 1 : 0], 20);
    cBuf.set([this.emissivePos[0], this.emissivePos[1], this.emissivePos[2], this.emissiveRadius], 24);
    cBuf.set([this.emissiveCol[0], this.emissiveCol[1], this.emissiveCol[2], this.viewMode], 28);
    cBuf.set([this.width, this.height, this.aoW, this.aoH], 32);
    cBuf.set([s.sdfMin[0], s.sdfMin[1], s.sdfMin[2], RAD_SCALE], 36);
    cBuf.set([1 / s.sdfSpan[0], 1 / s.sdfSpan[1], 1 / s.sdfSpan[2], (this.useGI && this.useReflections) ? 1 : 0], 40);
    cBuf.set(dynPR, 44);
    cBuf.set(dynCR, 60);
    d.queue.writeBuffer(this.compUBuf, 0, cBuf);

    // Fully-settled static fast-path: skip G-buffer + trace + temporal + denoise completely when
    // camera, sun, orb & dynamic objects are still and SHaRC cache + shadows + reflections have converged!
    const fullySettled = camSame && !hasDyn && this.stillFrames >= 72 && this.lastSkipPct >= 90 && this._lastCompBG;
    if (fullySettled) {
      const enc = d.createCommandEncoder();
      const fp = enc.beginRenderPass({
        colorAttachments: [{
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.07, g: 0.09, b: 0.13, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: { view: this.fullDepth.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        ...(this.hasTimestamp ? { timestampWrites: { querySet: this.tsQuery, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {}),
      });
      fp.setPipeline(this.compPipe);
      fp.setBindGroup(0, this._lastCompBG);
      fp.setVertexBuffer(0, s.vb);
      fp.setIndexBuffer(s.ib, 'uint32');
      fp.drawIndexed(s.indexCount);
      if (this.viewMode === 0 && (this.emissiveCol[0] + this.emissiveCol[1] + this.emissiveCol[2]) > 1e-3) {
        const oBuf = new Float32Array(24);
        oBuf.set(vp, 0);
        oBuf.set([this.emissivePos[0], this.emissivePos[1], this.emissivePos[2], this.emissiveRadius], 16);
        oBuf.set([this.emissiveCol[0], this.emissiveCol[1], this.emissiveCol[2], 1], 20);
        d.queue.writeBuffer(this.orbUBuf, 0, oBuf);
        fp.setPipeline(this.orbPipe);
        fp.setBindGroup(0, this.orbBG);
        fp.setVertexBuffer(0, this.orbVB);
        fp.setIndexBuffer(this.orbIB, 'uint32');
        fp.drawIndexed(this.orbIdxCount);
      }
      fp.end();
      if (this.hasTimestamp && !this._tsMapped) {
        enc.resolveQuerySet(this.tsQuery, 0, 2, this.tsResolve, 0);
        enc.copyBufferToBuffer(this.tsResolve, 0, this.tsRead, 0, 16);
      }
      d.queue.submit([enc.finish()]);
      this.frame++;
      if (this.hasTimestamp && !this._tsMapped) {
        this._tsMapped = true;
        this.tsRead.mapAsync(GPUMapMode.READ).then(() => {
          const ts = new BigInt64Array(this.tsRead.getMappedRange());
          const dt = Number(ts[1] - ts[0]) / 1e6;
          if (dt > 0 && dt < 200) this.lastGpuMs = dt;
          this.tsRead.unmap();
          this._tsMapped = false;
        }).catch(() => { this._tsMapped = false; });
      }
      return;
    }

    d.queue.writeBuffer(this.statsBuf, 0, new Uint32Array([0, 0, 0, 0]));

    const enc = d.createCommandEncoder();

    // Pass 1: Half-Res G-Buffer
    const PF0 = this.profileStages && this.hasTimestamp;
    const gp = enc.beginRenderPass({
      colorAttachments: [
        { view: this.gPosDepth[curIdx].createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        { view: this.gNormal[curIdx].createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
        { view: this.gAlbedo.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: { view: this.gDepth.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      ...(PF0 ? { timestampWrites: { querySet: this.pfQuery, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : (this.hasTimestamp ? { timestampWrites: { querySet: this.tsQuery, beginningOfPassWriteIndex: 0 } } : {})),
    });
    gp.setPipeline(this.gPipe);
    gp.setBindGroup(0, this.gBG);
    gp.setVertexBuffer(0, s.vb);
    gp.setIndexBuffer(s.ib, 'uint32');
    gp.drawIndexed(s.indexCount);
    if (dynCount > 0) {
      gp.setPipeline(this.dynGPipe);
      gp.setBindGroup(0, this.dynGBG);
      gp.setVertexBuffer(0, this.orbVB);
      gp.setIndexBuffer(this.orbIB, 'uint32');
      gp.drawIndexed(this.orbIdxCount, dynCount);
    }
    gp.end();

    // Pass 2 & 3: Trace (BVH2 + 2x2 Occlusion-Point Reuse + SHaRC Hash) + Temporal EMA + A-Trous Denoise
    // With profileStages each compute stage gets its own pass and timestamp pair; otherwise one pass.
    const PF = this.profileStages && this.hasTimestamp;
    const pfNames = [];
    let cp;
    const stage = (name) => {
      if (!PF) { if (!cp) cp = enc.beginComputePass(); return; }
      if (cp) cp.end();
      const i = pfNames.length; pfNames.push(name);
      cp = enc.beginComputePass({ timestampWrites: { querySet: this.pfQuery, beginningOfPassWriteIndex: 2 + 2 * i, endOfPassWriteIndex: 3 + 2 * i } });
    };
    stage('trace');
    cp.setPipeline(this.tracePipe);
    cp.setBindGroup(0, (q.multiBounce ? this.traceBG2B : this.traceBG1B)[curIdx]);
    cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));

    stage('temporal');
    cp.setPipeline(this.tempPipe);
    cp.setBindGroup(0, this.tempBG[curIdx]);
    cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));

    if (traceRefl || (this.useGI && !this.useReflections && this.stillFrames < 2)) {
      stage('reflTrace');
      cp.setPipeline(this.reflTracePipe);
      cp.setBindGroup(0, (q.multiBounce ? this.reflTraceBG2B : this.reflTraceBG1B)[curIdx]);
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));
      stage('reflFilter');
      cp.setPipeline(this.reflFiltPipe);
      cp.setBindGroup(0, this.reflFiltBG[curIdx]);
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));
    }

    let compBG = this.compBGHist[curIdx];
    let dynCompBG = this.dynCompBGHist[curIdx];
    if (this.useGI) {
      stage('denoise');
      cp.setPipeline(this.denoisePipe);
      cp.setBindGroup(0, this.denoiseBG1[curIdx]);
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));
      compBG = this.compBGD1[curIdx];
      dynCompBG = this.dynCompBGD1[curIdx];
      if (effDenoisePasses >= 2) {
        cp.setBindGroup(0, this.denoiseBG2[curIdx]);
        cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));
        compBG = this.compBGD2[curIdx];
        dynCompBG = this.dynCompBGD2[curIdx];
      }
      if (effDenoisePasses >= 3) {
        cp.setBindGroup(0, this.denoiseBG3[curIdx]);
        cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));
        compBG = this.compBGD1[curIdx];
        dynCompBG = this.dynCompBGD1[curIdx];
      }
    } else {
      // Single stride-1 plane-aware AO polish dissolves SHaRC cell jitter while preserving sharp contacts
      stage('denoise');
      cp.setPipeline(this.denoisePipe);
      cp.setBindGroup(0, this.denoiseBG1[curIdx]);
      cp.dispatchWorkgroups(Math.ceil(this.aoW / 8), Math.ceil(this.aoH / 8));
      compBG = this.compBGD1[curIdx];
      dynCompBG = this.dynCompBGD1[curIdx];
    }
    cp.end();

    // Pass 4: Full-Res Composite
    const fp = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.07, g: 0.09, b: 0.13, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: { view: this.fullDepth.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      ...(PF ? { timestampWrites: { querySet: this.pfQuery, beginningOfPassWriteIndex: 30, endOfPassWriteIndex: 31 } } : (this.hasTimestamp ? { timestampWrites: { querySet: this.tsQuery, endOfPassWriteIndex: 1 } } : {})),
    });
    fp.setPipeline(this.compPipe);
    fp.setBindGroup(0, compBG);
    this._lastCompBG = compBG;
    this._finalAOGITex = compBG === this.compBGD2[curIdx] ? this.denoiseB : (compBG === this.compBGD1[curIdx] ? this.denoiseA : this.histAOGI[curIdx]);
    fp.setVertexBuffer(0, s.vb);
    fp.setIndexBuffer(s.ib, 'uint32');
    fp.drawIndexed(s.indexCount);
    if (dynCount > 0) {
      fp.setPipeline(this.dynCompPipe);
      fp.setBindGroup(0, dynCompBG);
      fp.setVertexBuffer(0, this.orbVB);
      fp.setIndexBuffer(this.orbIB, 'uint32');
      fp.drawIndexed(this.orbIdxCount, dynCount);
    }
    if (this.viewMode === 0 && (this.emissiveCol[0] + this.emissiveCol[1] + this.emissiveCol[2]) > 1e-3) {
      const oBuf = new Float32Array(24);
      oBuf.set(vp, 0);
      oBuf.set([this.emissivePos[0], this.emissivePos[1], this.emissivePos[2], this.emissiveRadius], 16);
      oBuf.set([this.emissiveCol[0], this.emissiveCol[1], this.emissiveCol[2], 1], 20);
      d.queue.writeBuffer(this.orbUBuf, 0, oBuf);
      fp.setPipeline(this.orbPipe);
      fp.setBindGroup(0, this.orbBG);
      fp.setVertexBuffer(0, this.orbVB);
      fp.setIndexBuffer(this.orbIB, 'uint32');
      fp.drawIndexed(this.orbIdxCount);
    }
    fp.end();

    this.prevVP.set(vp);
    this.hasPrev = true;
    this.pingIdx = 1 - curIdx;

    if (!this._statsMapped) {
      enc.copyBufferToBuffer(this.statsBuf, 0, this.statsRead, 0, 16);
    }
    if (PF) {
      enc.resolveQuerySet(this.pfQuery, 0, 32, this.pfResolve, 0);
      if (!this._pfMapped) enc.copyBufferToBuffer(this.pfResolve, 0, this.pfRead, 0, 256);
    } else if (this.hasTimestamp && !this._tsMapped) {
      enc.resolveQuerySet(this.tsQuery, 0, 2, this.tsResolve, 0);
      enc.copyBufferToBuffer(this.tsResolve, 0, this.tsRead, 0, 16);
    }
    d.queue.submit([enc.finish()]);
    this.frame++;
    if (PF && !this._pfMapped) {
      this._pfMapped = true;
      this.pfPromise = this.pfRead.mapAsync(GPUMapMode.READ).then(() => {
        const ts = new BigInt64Array(this.pfRead.getMappedRange().slice(0));
        this.pfRead.unmap();
        this._pfMapped = false;
        const out = {};
        out.gbuffer = Number(ts[1] - ts[0]) / 1e6;
        for (let i = 0; i < pfNames.length; i++) out[pfNames[i]] = (out[pfNames[i]] || 0) + Number(ts[3 + 2 * i] - ts[2 + 2 * i]) / 1e6;
        out.composite = Number(ts[31] - ts[30]) / 1e6;
        out.total = Number(ts[31] - ts[0]) / 1e6;
        this.lastProfile = out;
        return out;
      });
    }

    if (!this._statsMapped) {
      this._statsMapped = true;
      this.statsRead.mapAsync(GPUMapMode.READ).then(() => {
        const arr = new Uint32Array(this.statsRead.getMappedRange());
        const tr = arr[0], sk = arr[1];
        this.lastSkipPct = (tr + sk) > 0 ? (100 * sk) / (tr + sk) : 0;
        this.statsRead.unmap();
        this._statsMapped = false;
      }).catch(() => { this._statsMapped = false; });
    }
    if (!PF && this.hasTimestamp && !this._tsMapped) {
      this._tsMapped = true;
      this.tsRead.mapAsync(GPUMapMode.READ).then(() => {
        const ts = new BigInt64Array(this.tsRead.getMappedRange());
        const dt = Number(ts[1] - ts[0]) / 1e6;
        if (dt > 0 && dt < 200) this.lastGpuMs = dt;
        this.tsRead.unmap();
        this._tsMapped = false;
      }).catch(() => { this._tsMapped = false; });
    }
  }
}
