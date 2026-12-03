// Exact-hit AO + 1-bounce diffuse GI tracer for the Unified WebGPU Compute Backend.
//
// Estimator (unbiased against tools/trace_gi.cpp, which defines the 512-ray reference):
//   giIrr(x) = (1/pi) * Int L(y) cos(theta_x) dw,   L(y) = albedo_y * (C_sun * (n_y . s) * V_sun(y) + C_sky * skyF(n_y))
//   ao(x)    = fraction of cosine-weighted directions with no hit inside 1.12 m
//
// 1. Every ray is decided by TRIANGLES. The FP16 SDF is only an empty-space skipper: trilinear
//    interpolation of an exact distance field sampled at voxel centres is wrong by at most
//    epsSafe = sqrt(3)/2 * voxel (1-Lipschitz bound), so a step of (d - epsSafe) can never cross a
//    surface, and whenever d < epsSafe + minStep the next contactRange metres are tested exactly
//    against the quantized SAH contact BVH2 of the cell the segment starts in (that tree is exact for
//    any segment of length <= contactRange starting inside its cell). No hit threshold, no soft
//    visibility, no voxel light leak.
// 2. Hit shading is exact: per-triangle albedo (packed in the .w of the leaf-ordered triangle
//    texels), geometric normal, and hard sun visibility from a rasterized sun depth map.
// 3. The sun bounce is multiple-importance sampled: cosine rays + resampled importance sampling of a
//    reflective shadow map (every RSM texel carries the same sun flux), combined with the balance
//    heuristic so the 1/r^2 singularity in concave corners stays with the cosine rays. The sky
//    bounce is left to the cosine rays (smooth, low variance).
//
// Quasi-random numbers: Cranley-Patterson rotated Halton(2,3) / R2 sequences per pixel; u.sdfMin.w
// and u.sdfInvSpan.w hold an integer pixel shift ("seed") used only by the bias/variance benchmark.

export const TRACE_WGSL = /* wgsl */`
struct TraceU {
  viewProj: mat4x4<f32>,
  sdfMin: vec4<f32>,        // xyz=sdfMin, w=seedShiftX
  sdfInvSpan: vec4<f32>,    // xyz=1/span, w=seedShiftY
  gridMinSize: vec4<f32>,   // xyz=gridMin, w=gridSize
  gridDimsRange: vec4<f32>, // xyz=gridDims, w=contactRange
  sunDirScale: vec4<f32>,   // xyz=sunDir, w=radScale
  emissivePos: vec4<f32>,   // xyz=pos, w=radius
  emissiveCol: vec4<f32>,   // rgb=col, w=giMaxDist
  params: vec4<f32>,        // x=W, y=H, z=frame, w=contactBias
  flags: vec4<u32>,         // x=rays, y=maxSamples, z=useGI(0/1), w=useHash(0/1)
  extra: vec4<u32>,         // x=shadowSteps, y=tableMask, z=flags(bit1=traceSh,bit2=multiBounce,bit3=dyn,bit4=debugStats), w=bvhNodeCount
  rootMin: vec4<f32>,
  rootSpan: vec4<f32>,
  dynPosRad: array<vec4<f32>, 4>,
  dynColRough: array<vec4<f32>, 4>,
  sunVP: mat4x4<f32>,       // world -> sun clip (orthographic, z in [0,1])
  rsmO: vec4<f32>,          // world position of RSM uv (0,0) at depth 0
  rsmU: vec4<f32>,          // world vector spanning u in [0,1]
  rsmV: vec4<f32>,          // world vector spanning v in [0,1]
  rsmD: vec4<f32>,          // world vector spanning depth in [0,1]
  rsm: vec4<f32>,           // x=RSM footprint area (m^2), y=rsmRes, z=shadowTexelWorld, w=epsSafe
  light: vec4<u32>,         // x=RIS candidates M, y=light samples per pixel, z=max march iterations, w=unused
};

struct HashEntry {
  key: atomic<u32>,
  aoSum: atomic<u32>,
  giR: atomic<u32>,
  giG: atomic<u32>,
  giB: atomic<u32>,
  count: atomic<u32>,
  lastFrame: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: TraceU;
@group(0) @binding(1) var gPosDepth: texture_2d<f32>;
@group(0) @binding(2) var gNormal: texture_2d<f32>;
@group(0) @binding(3) var sdfTex: texture_3d<f32>;
@group(0) @binding(4) var radVol: texture_3d<f32>;
@group(0) @binding(5) var linSamp: sampler;
@group(0) @binding(6) var<storage, read> bvhNodes: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> bvhTris: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> bvhGrid: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> hashTable: array<HashEntry>;
@group(0) @binding(10) var outAOGI: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var outMeta: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(13) var shadowTex: texture_depth_2d;
@group(0) @binding(14) var shadowSamp: sampler_comparison;
@group(0) @binding(15) var rsmDepth: texture_depth_2d;
@group(0) @binding(16) var rsmNor: texture_2d<f32>;
@group(0) @binding(17) var rsmAlb: texture_2d<f32>;
@group(0) @binding(18) var radVolDirect: texture_3d<f32>;

const PI = 3.14159265;
const AO_R = 1.12;
const NO_TRI = 0xFFFFFFFFu;
const DYN_TRI = 0xFFFFFFF0u; // DYN_TRI + i = analytic dynamic sphere i
const C_SUN = vec3<f32>(3.10, 2.90, 2.55);
const C_SKY = vec3<f32>(0.56, 0.64, 0.76);

fn ign(q: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715))));
}

fn vdc2(bits_in: u32) -> f32 {
  var b = bits_in;
  b = (b << 16u) | (b >> 16u);
  b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
  b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
  b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
  b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
  return f32(b) * 2.3283064365386963e-10;
}

fn vdc3(n_in: u32) -> f32 {
  var n = n_in;
  var f = 1.0;
  var r = 0.0;
  for (var j = 0u; j < 6u; j++) {
    f /= 3.0;
    r += f * f32(n % 3u);
    n /= 3u;
  }
  return r;
}

fn pcg(v_in: u32) -> u32 {
  var state = v_in * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn hashCell(cx: i32, cy: i32, cz: i32, nCode: u32, lod: u32) -> vec2<u32> {
  let ux = bitcast<u32>(cx);
  let uy = bitcast<u32>(cy);
  let uz = bitcast<u32>(cz);
  let h1 = pcg(ux ^ pcg(uy ^ pcg(uz ^ pcg((nCode << 5u) | lod))));
  var h2 = pcg(uz ^ pcg(ux ^ pcg(uy ^ pcg(((lod << 12u) | nCode) ^ 0x9e3779b9u))));
  if (h2 == 0u) { h2 = 1u; }
  return vec2<u32>(h1, h2);
}

// Static baked SDF only (dynamic objects are intersected analytically / through their own BVH).
fn sampleSDFStatic(p: vec3<f32>) -> f32 {
  let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
  if (all(uv >= vec3<f32>(0.0)) && all(uv <= vec3<f32>(1.0))) {
    return textureSampleLevel(sdfTex, linSamp, uv, 0.0).r;
  }
  return 1e4;
}

// Static SDF + dynamic spheres: used by the soft primary sun / orb shadow marches.
fn sampleSDF(p: vec3<f32>) -> f32 {
  var d = sampleSDFStatic(p);
  if ((u.extra.z & 8u) != 0u) {
    for (var i = 0u; i < 4u; i++) {
      let pr = u.dynPosRad[i];
      if (pr.w > 0.0) {
        d = min(d, length(p - pr.xyz) - pr.w);
      }
    }
  }
  return d;
}

fn sampleRadVol(p: vec3<f32>) -> vec3<f32> {
  let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
  if (any(uv < vec3<f32>(0.0)) || any(uv > vec3<f32>(1.0))) { return vec3<f32>(0.0); }
  return textureSampleLevel(radVol, linSamp, uv, 0.0).rgb * u.sunDirScale.w;
}

fn sampleRadVolDirect(p: vec3<f32>) -> vec3<f32> {
  let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
  if (any(uv < vec3<f32>(0.0)) || any(uv > vec3<f32>(1.0))) { return vec3<f32>(0.0); }
  return textureSampleLevel(radVolDirect, linSamp, uv, 0.0).rgb * u.sunDirScale.w;
}

// ---------------------------------------------------------------------------------------------
// Quantized dual-child BVH2 (contact grid of local trees, or one global tree when gridSize == 0)
// ---------------------------------------------------------------------------------------------
struct Cell {
  root: u32,
  cnt: u32,
  qMin: vec3<f32>,
  qScale: vec3<f32>,
};

fn cellAt(q: vec3<f32>) -> Cell {
  var c: Cell;
  c.root = 0u;
  c.cnt = 0u;
  c.qMin = u.rootMin.xyz;
  c.qScale = u.rootSpan.xyz * (1.0 / 65535.0);
  let gSize = u.gridMinSize.w;
  if (gSize > 0.0) {
    let gDims = vec3<i32>(u.gridDimsRange.xyz);
    let cell = vec3<i32>(floor((q - u.gridMinSize.xyz) / gSize));
    if (all(cell >= vec3<i32>(0)) && all(cell < gDims)) {
      let cid = u32((cell.z * gDims.y + cell.y) * gDims.x + cell.x);
      let bnd = bvhGrid[cid];
      let pad = u.gridDimsRange.w + abs(u.params.w);
      c.root = bnd.x;
      c.cnt = bnd.y;
      c.qMin = u.gridMinSize.xyz + vec3<f32>(cell) * gSize - vec3<f32>(pad);
      c.qScale = vec3<f32>((gSize + 2.0 * pad) * (1.0 / 65535.0));
    }
  } else {
    c.cnt = u.extra.w;
  }
  return c;
}

fn boxHit(nd: vec4<u32>, qInv: vec3<f32>, qOff: vec3<f32>, tMax: f32) -> f32 {
  let lo = vec3<f32>(f32(nd.x & 0xFFFFu), f32(nd.x >> 16u), f32(nd.y & 0xFFFFu));
  let hi = vec3<f32>(f32(nd.y >> 16u), f32(nd.z & 0xFFFFu), f32(nd.z >> 16u));
  let a = lo * qInv + qOff;
  let b = hi * qInv + qOff;
  let nearT = min(a, b);
  let farT = max(a, b);
  let t0 = max(0.0, max(nearT.x, max(nearT.y, nearT.z)));
  let t1 = min(tMax, min(farT.x, min(farT.y, farT.z)));
  return select(-1.0, t0, t1 >= t0);
}

// Closest hit in one leaf. bestTri receives the texel index of the triangle's v0.
fn testLeafHit(leafMeta: u32, origin: vec3<f32>, w: vec3<f32>, bestT: ptr<function, f32>, bestTri: ptr<function, u32>) {
  let first = (leafMeta & 0x7FFFFFFFu) >> 3u;
  let count = leafMeta & 7u;
  for (var j = 0u; j < count; j++) {
    let tri = (first + j) * 3u;
    let v0 = bvhTris[tri].xyz;
    let e1 = bvhTris[tri + 1u].xyz;
    let e2 = bvhTris[tri + 2u].xyz;
    let h = cross(w, e2);
    let det = dot(e1, h);
    if (abs(det) < 1e-10) { continue; }
    let invDet = 1.0 / det;
    let s = origin - v0;
    let uu = dot(s, h) * invDet;
    if (uu < 0.0 || uu > 1.0) { continue; }
    let q = cross(s, e1);
    let vv = dot(w, q) * invDet;
    if (vv < 0.0 || uu + vv > 1.0) { continue; }
    let dist = dot(e2, q) * invDet;
    if (dist > 0.0 && dist < *bestT) {
      *bestT = dist;
      *bestTri = tri;
    }
  }
}

// Exact closest hit on the segment [0, *bestT] (full [0, tMax] for global BVH2; <= contactRange for grid trees).
fn bvhSegClosest(origin: vec3<f32>, w: vec3<f32>, c: Cell, bestT: ptr<function, f32>, bestTri: ptr<function, u32>) {
  if (c.cnt == 0u) { return; }
  let inv = vec3<f32>(1.0) / vec3<f32>(
    select(w.x, 1e-12, abs(w.x) < 1e-12),
    select(w.y, 1e-12, abs(w.y) < 1e-12),
    select(w.z, 1e-12, abs(w.z) < 1e-12)
  );
  let qInv = c.qScale * inv;
  let qOff = (c.qMin - origin) * inv;
  if (c.cnt == 1u) {
    let nd = bvhNodes[c.root];
    if (boxHit(nd, qInv, qOff, *bestT) >= 0.0) { testLeafHit(nd.w, origin, w, bestT, bestTri); }
    return;
  }
  var stack: array<u32, 28>;
  var sp = 0u;
  var pair = c.root;
  for (var visit = 0u; visit < 768u; visit++) {
    let ndL = bvhNodes[pair];
    let ndR = bvhNodes[pair + 1u];
    let tL = boxHit(ndL, qInv, qOff, *bestT);
    let tR = boxHit(ndR, qInv, qOff, *bestT);
    var hitL = tL >= 0.0;
    var hitR = tR >= 0.0;
    if (hitL && (ndL.w & 0x80000000u) != 0u) {
      testLeafHit(ndL.w, origin, w, bestT, bestTri);
      hitL = false;
      if (hitR && tR >= *bestT) { hitR = false; }
    }
    if (hitR && (ndR.w & 0x80000000u) != 0u) {
      testLeafHit(ndR.w, origin, w, bestT, bestTri);
      hitR = false;
      if (hitL && tL >= *bestT) { hitL = false; }
    }
    if (hitL && hitR) {
      if (tL <= tR) {
        if (sp < 28u) { stack[sp] = ndR.w; sp += 1u; }
        pair = ndL.w;
      } else {
        if (sp < 28u) { stack[sp] = ndL.w; sp += 1u; }
        pair = ndR.w;
      }
      continue;
    }
    if (hitL) { pair = ndL.w; continue; }
    if (hitR) { pair = ndR.w; continue; }
    if (sp == 0u) { break; }
    sp -= 1u;
    pair = stack[sp];
  }
}

fn testLeafAny(leafMeta: u32, origin: vec3<f32>, w: vec3<f32>, tMax: f32) -> bool {
  let first = (leafMeta & 0x7FFFFFFFu) >> 3u;
  let count = leafMeta & 7u;
  for (var j = 0u; j < count; j++) {
    let tri = (first + j) * 3u;
    let v0 = bvhTris[tri].xyz;
    let e1 = bvhTris[tri + 1u].xyz;
    let e2 = bvhTris[tri + 2u].xyz;
    let h = cross(w, e2);
    let det = dot(e1, h);
    if (abs(det) < 1e-10) { continue; }
    let invDet = 1.0 / det;
    let s = origin - v0;
    let uu = dot(s, h) * invDet;
    if (uu < 0.0 || uu > 1.0) { continue; }
    let q = cross(s, e1);
    let vv = dot(w, q) * invDet;
    if (vv < 0.0 || uu + vv > 1.0) { continue; }
    let dist = dot(e2, q) * invDet;
    if (dist > 0.0 && dist <= tMax) { return true; }
  }
  return false;
}

// Exact any-hit on the segment [0, tMax] (near-first order terminates occluded rays sooner).
fn bvhSegAny(origin: vec3<f32>, w: vec3<f32>, c: Cell, tMax: f32) -> bool {
  if (c.cnt == 0u) { return false; }
  let inv = vec3<f32>(1.0) / vec3<f32>(
    select(w.x, 1e-12, abs(w.x) < 1e-12),
    select(w.y, 1e-12, abs(w.y) < 1e-12),
    select(w.z, 1e-12, abs(w.z) < 1e-12)
  );
  let qInv = c.qScale * inv;
  let qOff = (c.qMin - origin) * inv;
  if (c.cnt == 1u) {
    let nd = bvhNodes[c.root];
    if (boxHit(nd, qInv, qOff, tMax) < 0.0) { return false; }
    return testLeafAny(nd.w, origin, w, tMax);
  }
  var stack: array<u32, 28>;
  var sp = 0u;
  var pair = c.root;
  for (var visit = 0u; visit < 768u; visit++) {
    let ndL = bvhNodes[pair];
    let ndR = bvhNodes[pair + 1u];
    let tL = boxHit(ndL, qInv, qOff, tMax);
    let tR = boxHit(ndR, qInv, qOff, tMax);
    var hitL = tL >= 0.0;
    var hitR = tR >= 0.0;
    if (hitL && (ndL.w & 0x80000000u) != 0u) {
      if (testLeafAny(ndL.w, origin, w, tMax)) { return true; }
      hitL = false;
    }
    if (hitR && (ndR.w & 0x80000000u) != 0u) {
      if (testLeafAny(ndR.w, origin, w, tMax)) { return true; }
      hitR = false;
    }
    if (hitL && hitR) {
      if (tL <= tR) {
        if (sp < 28u) { stack[sp] = ndR.w; sp += 1u; }
        pair = ndL.w;
      } else {
        if (sp < 28u) { stack[sp] = ndL.w; sp += 1u; }
        pair = ndR.w;
      }
      continue;
    }
    if (hitL) { pair = ndL.w; continue; }
    if (hitR) { pair = ndR.w; continue; }
    if (sp == 0u) { break; }
    sp -= 1u;
    pair = stack[sp];
  }
  return false;
}

// Analytic dynamic spheres: closest positive root inside (0, tMax).
fn dynClosest(o: vec3<f32>, w: vec3<f32>, bestT: ptr<function, f32>, bestTri: ptr<function, u32>) {
  if ((u.extra.z & 8u) == 0u) { return; }
  for (var i = 0u; i < 4u; i++) {
    let pr = u.dynPosRad[i];
    if (pr.w <= 0.0) { continue; }
    let oc = o - pr.xyz;
    let b = dot(oc, w);
    let cc = dot(oc, oc) - pr.w * pr.w;
    let disc = b * b - cc;
    if (disc < 0.0) { continue; }
    let sq = sqrt(disc);
    var t = -b - sq;
    if (t <= 1e-4) { t = -b + sq; }
    if (t > 1e-4 && t < *bestT) { *bestT = t; *bestTri = DYN_TRI + i; }
  }
}

fn dynAny(o: vec3<f32>, w: vec3<f32>, tMax: f32) -> bool {
  if ((u.extra.z & 8u) == 0u) { return false; }
  for (var i = 0u; i < 4u; i++) {
    let pr = u.dynPosRad[i];
    if (pr.w <= 0.0) { continue; }
    let oc = o - pr.xyz;
    let b = dot(oc, w);
    let cc = dot(oc, oc) - pr.w * pr.w;
    let disc = b * b - cc;
    if (disc < 0.0) { continue; }
    let sq = sqrt(disc);
    let t0 = -b - sq;
    let t1 = -b + sq;
    if ((t0 > 1e-4 && t0 <= tMax) || (t0 <= 1e-4 && t1 > 1e-4 && t1 <= tMax)) { return true; }
  }
  return false;
}

struct Hit {
  t: f32,
  tri: u32,
};

// Exact closest static-triangle hit on [0, tMax] along origin + w * t.
// Fast path (gridSize == 0): single front-to-back Global Quantized SAH BVH2 walk (0 SDF steps, 0 restarts).
// Gridded fallback (gridSize > 0): local contact cell + 1-Lipschitz SDF empty-sphere skip.
fn traceClosest(origin: vec3<f32>, w: vec3<f32>, tMax: f32, c0: Cell, skipFirst: bool) -> Hit {
  if (u.gridMinSize.w <= 0.0) {
    var bestT = tMax;
    var bestTri = NO_TRI;
    bvhSegClosest(origin, w, c0, &bestT, &bestTri);
    return Hit(bestT, bestTri);
  }
  let cR = u.gridDimsRange.w;
  let epsSafe = u.rsm.w;
  let tau = epsSafe + 0.03;
  var bestT = min(cR, tMax);
  var bestTri = NO_TRI;
  if (!skipFirst) {
    bvhSegClosest(origin, w, c0, &bestT, &bestTri);
    if (bestTri != NO_TRI) { return Hit(bestT, bestTri); }
  }
  var s = cR;
  let maxIt = u.light.z;
  for (var k = 0u; k < maxIt; k++) {
    if (s >= tMax) { break; }
    let q = origin + w * s;
    let d = sampleSDFStatic(q);
    if (d > 100.0) { break; }
    if (d < tau) {
      bestT = min(cR, tMax - s);
      bvhSegClosest(q, w, cellAt(q), &bestT, &bestTri);
      if (bestTri != NO_TRI) { return Hit(s + bestT, bestTri); }
      s += cR;
    } else {
      s += d - epsSafe;
    }
  }
  return Hit(tMax, NO_TRI);
}

// Exact static-triangle visibility on [0, tMax].
fn traceAny(origin: vec3<f32>, w: vec3<f32>, tMax: f32, c0: Cell, skipFirst: bool) -> bool {
  if (u.gridMinSize.w <= 0.0) {
    return bvhSegAny(origin, w, c0, tMax);
  }
  let cR = u.gridDimsRange.w;
  let epsSafe = u.rsm.w;
  let tau = epsSafe + 0.03;
  if (!skipFirst) {
    if (bvhSegAny(origin, w, c0, min(cR, tMax))) { return true; }
  }
  var s = cR;
  let maxIt = u.light.z;
  for (var k = 0u; k < maxIt; k++) {
    if (s >= tMax) { break; }
    let q = origin + w * s;
    let d = sampleSDFStatic(q);
    if (d > 100.0) { break; }
    if (d < tau) {
      if (bvhSegAny(q, w, cellAt(q), min(cR, tMax - s))) { return true; }
      s += cR;
    } else {
      s += d - epsSafe;
    }
  }
  return false;
}

// Hard sun visibility at a surface point from the rasterized sun depth map (2x2 PCF).
fn sunVisibility(hp: vec3<f32>, hn: vec3<f32>) -> f32 {
  let q = hp + hn * (0.004 + 1.5 * u.rsm.z);
  let clip = u.sunVP * vec4<f32>(q, 1.0);
  let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
  if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return 1.0; }
  return textureSampleCompareLevel(shadowTex, shadowSamp, uv, clip.z);
}

fn sdfSunShadow(pos: vec3<f32>, nor: vec3<f32>, sDir: vec3<f32>, px: vec2<f32>, frame: u32) -> f32 {
  let ndl = dot(nor, sDir);
  if (ndl <= 0.001) { return 0.0; }
  // Stochastic 1.6-deg solar disk jitter + initial step phase jitter:
  // eliminates deterministic SDF step/voxel contour bands when temporally accumulated.
  let ax = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(sDir.x) < 0.9);
  let st = normalize(cross(sDir, ax));
  let sb = cross(sDir, st);
  let u1 = fract(ign(px + vec2<f32>(19.0, 73.0)) + vdc2(frame));
  let u2 = fract(ign(px + vec2<f32>(53.0, 11.0)) + vdc3(frame));
  let rad = 0.028 * sqrt(u1);
  let ang = 6.2831853 * u2;
  let dir = normalize(sDir + st * (rad * cos(ang)) + sb * (rad * sin(ang)));
  let ro = pos + nor * 0.028 + dir * 0.015;
  var t = 0.012 + 0.055 * fract(ign(px + vec2<f32>(7.0, 41.0)) + vdc2(frame + 17u));
  var res = 1.0;
  let steps = max(u.extra.x, 28u);
  for (var s = 0u; s < steps; s++) {
    let d = sampleSDF(ro + dir * t);
    if (d > 100.0) { break; }
    let tol = min(0.010, 0.20 * t * max(ndl, 0.15));
    let dc = d - tol;
    if (dc <= 0.0) { return 0.0; }
    res = min(res, 10.0 * dc / t);
    if (res < 0.01) { return 0.0; }
    t += max(d * 0.72, 0.018);
    if (t > 10.5) { break; }
  }
  res = clamp(res, 0.0, 1.0);
  return res * res * (3.0 - 2.0 * res);
}

fn sdfPointShadow(pos: vec3<f32>, nor: vec3<f32>, lp: vec3<f32>, rLim: f32, px: vec2<f32>, frame: u32) -> f32 {
  // Stochastic spherical area-light jitter across the orb's disk + initial step phase jitter.
  let u1 = fract(ign(px + vec2<f32>(31.0, 67.0)) + vdc2(frame + 5u));
  let u2 = fract(ign(px + vec2<f32>(71.0, 29.0)) + vdc3(frame + 5u));
  let zJ = 1.0 - 2.0 * u1;
  let rJ = sqrt(max(0.0, 1.0 - zJ * zJ));
  let phiJ = 6.2831853 * u2;
  let jitteredLP = lp + vec3<f32>(rJ * cos(phiJ), rJ * sin(phiJ), zJ) * (rLim * 0.72);
  let toL = jitteredLP - pos;
  let dist = length(toL);
  if (dist < rLim + 0.03 || dist > 7.5) { return 1.0; }
  let lDir = toL / dist;
  if (dot(nor, lDir) <= 0.001) { return 0.0; }
  let ro = pos + nor * 0.025 + lDir * 0.012;
  var t = 0.012 + 0.045 * fract(ign(px + vec2<f32>(13.0, 47.0)) + vdc2(frame + 23u));
  let tMax = dist - rLim * 0.35 - 0.02;
  var res = 1.0;
  for (var s = 0u; s < 36u; s++) {
    let d = sampleSDF(ro + lDir * t);
    if (d < 0.008) { return 0.0; }
    res = min(res, 7.0 * d / t);
    if (res < 0.01) { return 0.0; }
    t += max(d * 0.72, 0.016);
    if (t > tMax) { break; }
  }
  res = clamp(res, 0.0, 1.0);
  return res * res * (3.0 - 2.0 * res);
}

// Cheap deterministic point-light visibility for the orb term at bounce hits (12 SDF steps).
fn orbVisAtHit(hp: vec3<f32>, hn: vec3<f32>) -> f32 {
  let toL = u.emissivePos.xyz - hp;
  let dist = length(toL);
  if (dist < u.emissivePos.w + 0.04) { return 1.0; }
  let lDir = toL / dist;
  let ro = hp + hn * 0.05 + lDir * 0.03;
  var t = 0.03;
  let tMax = dist - u.emissivePos.w - 0.03;
  var res = 1.0;
  for (var s = 0u; s < 12u; s++) {
    let d = sampleSDFStatic(ro + lDir * t);
    if (d < 0.01) { return 0.0; }
    res = min(res, 6.0 * d / t);
    t += max(d * 0.85, 0.06);
    if (t > tMax) { break; }
  }
  return clamp(res, 0.0, 1.0);
}

struct Surf {
  n: vec3<f32>,   // geometric unit normal facing the incoming ray
  alb: vec3<f32>,
};

fn hitSurface(h: Hit, o: vec3<f32>, w: vec3<f32>) -> Surf {
  var s: Surf;
  if (h.tri >= DYN_TRI) {
    let i = h.tri - DYN_TRI;
    s.n = normalize(o + w * h.t - u.dynPosRad[i].xyz);
    s.alb = u.dynColRough[i].rgb;
    return s;
  }
  let a = bvhTris[h.tri];
  let b = bvhTris[h.tri + 1u];
  let c = bvhTris[h.tri + 2u];
  var gn = normalize(cross(b.xyz, c.xyz));
  if (dot(gn, w) > 0.0) { gn = -gn; }
  s.n = gn;
  s.alb = vec3<f32>(a.w, b.w, c.w);
  return s;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let W = u32(u.params.x);
  let H = u32(u.params.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let iq = vec2<i32>(gid.xy);

  let pd = textureLoad(gPosDepth, iq, 0);
  let gn = textureLoad(gNormal, iq, 0);
  let viewDepth = pd.w;
  if (!(viewDepth > 0.0 && gn.w > 0.5)) {
    textureStore(outAOGI, iq, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    textureStore(outMeta, iq, vec4<f32>(1.0, 1.0, 1.0, 0.0));
    return;
  }
  let p = pd.xyz;
  let n = normalize(gn.xyz);

  let frame = u32(u.params.z);
  let px = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5) + vec2<f32>(u.sdfMin.w, u.sdfInvSpan.w);
  let useGI = u.flags.z != 0u;
  let useHash = u.flags.w != 0u;
  let maxSamples = u.flags.y;
  let tableMask = u.extra.y;

  // 1) SHaRC world-space spatial hash lookup (distance-LOD + tangent-plane jitter)
  var slotFound = 0xFFFFFFFFu;
  var cacheHit = false;
  var cachedAO = 1.0;
  var cachedGI = vec3<f32>(0.0);
  var cachedCount = 0u;

  let ax = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.9);
  let tVec = normalize(cross(n, ax));
  let bVec = cross(n, tVec);

  if (useHash) {
    let lod = u32(clamp(floor(log2(max(viewDepth * 0.25, 0.5))), 0.0, 4.0));
    let cellSize = 0.028 * exp2(f32(lod));
    let jx = (fract(ign(px + vec2<f32>(11.0, 23.0)) + vdc2(frame)) - 0.5) * cellSize;
    let jy = (fract(ign(px + vec2<f32>(41.0, 7.0)) + vdc3(frame)) - 0.5) * cellSize;
    let pj = p + tVec * jx + bVec * jy;
    let cx = i32(floor(pj.x / cellSize));
    let cy = i32(floor(pj.y / cellSize));
    let cz = i32(floor(pj.z / cellSize));
    let nxQ = u32(clamp(floor((n.x * 0.5 + 0.5) * 3.99), 0.0, 3.0));
    let nyQ = u32(clamp(floor((n.y * 0.5 + 0.5) * 3.99), 0.0, 3.0));
    let nzQ = u32(clamp(floor((n.z * 0.5 + 0.5) * 3.99), 0.0, 3.0));
    let nCode = nxQ | (nyQ << 2u) | (nzQ << 4u);
    let h = hashCell(cx, cy, cz, nCode, lod);
    let baseSlot = h.x & tableMask;
    let key = h.y;

    for (var probe = 0u; probe < 12u; probe++) {
      let sIdx = (baseSlot + probe) & tableMask;
      let existing = atomicLoad(&hashTable[sIdx].key);
      if (existing == key) {
        slotFound = sIdx;
        cachedCount = atomicLoad(&hashTable[sIdx].count);
        atomicStore(&hashTable[sIdx].lastFrame, frame);
        if (cachedCount > 0u) {
          let invC = 1.0 / (f32(cachedCount) * 65535.0);
          cachedAO = clamp(f32(atomicLoad(&hashTable[sIdx].aoSum)) * invC, 0.0, 1.0);
          cachedGI = vec3<f32>(
            f32(atomicLoad(&hashTable[sIdx].giR)),
            f32(atomicLoad(&hashTable[sIdx].giG)),
            f32(atomicLoad(&hashTable[sIdx].giB))
          ) * (u.sunDirScale.w * invC);
          if (cachedCount >= maxSamples) { cacheHit = true; }
        }
        break;
      }
      if (existing == 0u) {
        let res = atomicCompareExchangeWeak(&hashTable[sIdx].key, 0u, key);
        if (res.exchanged || res.old_value == key) {
          slotFound = sIdx;
          if (res.exchanged) {
            atomicStore(&hashTable[sIdx].aoSum, 0u);
            atomicStore(&hashTable[sIdx].giR, 0u);
            atomicStore(&hashTable[sIdx].giG, 0u);
            atomicStore(&hashTable[sIdx].giB, 0u);
            atomicStore(&hashTable[sIdx].count, 0u);
            atomicStore(&hashTable[sIdx].lastFrame, frame);
          }
          break;
        }
      }
    }
  }

  // 2) Trace exact AO + 1-bounce GI if this cell has not converged in the SHaRC cache
  var tracedAO = cachedAO;
  var tracedGI = cachedGI;
  var avgHitDist = AO_R;

  if (!cacheHit) {
    let nb = max(u.flags.x, 1u);
    let nl = select(0u, u.light.y, useGI);
    let giR = u.emissiveCol.w;
    let cRange = u.gridDimsRange.w;
    let origin = p + n * u.params.w;
    let sDir = normalize(u.sunDirScale.xyz);
    let hasOrb = dot(u.emissiveCol.rgb, u.emissiveCol.rgb) > 1e-4;
    let aR = u.rsm.x;

    // 1-Lipschitz empty-sphere skip for the first contact segment (only needed for gridded local BVH)
    var minCosClear = 2.0;
    if (u.gridMinSize.w > 0.0) {
      let dClear2 = sampleSDFStatic(p + n * (2.0 * cRange));
      if (dClear2 >= 2.0 * cRange - 0.004 && dClear2 < 1e3) {
        minCosClear = 0.25;
      } else {
        let dClear1 = sampleSDFStatic(p + n * cRange);
        if (dClear1 >= cRange - 0.003 && dClear1 < 1e3) { minCosClear = 0.5; }
      }
    }
    let c0 = cellAt(p);

    let su = ign(px);
    let sp = ign(px + vec2<f32>(37.0, 17.0));
    let fu = fract(su + vdc2(frame));
    let phiBase = 6.2831853 * fract(sp + vdc3(frame));

    var visSum = 0.0;
    var giSum = vec3<f32>(0.0);
    var hitDistSum = 0.0;

    // 2a) Cosine-weighted rays: AO + sky bounce + MIS-weighted sun bounce
    for (var i = 0u; i < 4u; i++) {
      if (i >= nb) { break; }
      let uu = clamp((f32(i) + fu) / f32(nb), 1e-4, 0.9999);
      let phi = phiBase + f32(i) * (6.2831853 / f32(nb));
      let cosn = sqrt(1.0 - uu);
      let sinT = sqrt(uu);
      let w = tVec * (sinT * cos(phi)) + bVec * (sinT * sin(phi)) + n * cosn;
      let tMax = select(AO_R, giR, useGI);
      var h = traceClosest(origin, w, tMax, c0, cosn >= minCosClear);
      var ht = h.t;
      var htri = h.tri;
      dynClosest(origin, w, &ht, &htri);
      h = Hit(ht, htri);
      if (h.tri == NO_TRI) {
        visSum += 1.0;
        hitDistSum += tMax;
        continue;
      }
      if (h.t > AO_R) { visSum += 1.0; }
      hitDistSum += h.t;
      if (useGI) {
        let sf = hitSurface(h, origin, w);
        let hp = origin + w * h.t;
        let skyF = 0.42 + 0.32 * max(0.0, sf.n.z);
        var rad = sf.alb * C_SKY * skyF;
        let ndl = max(0.0, dot(sf.n, sDir));
        if (ndl > 0.001) {
          let sv = sunVisibility(hp, sf.n);
          if (sv > 0.0) {
            // Balance heuristic against RSM light sampling (solid-angle densities at x)
            var wB = 1.0;
            if (nl > 0u) {
              let cosy = max(dot(sf.n, -w), 1e-4);
              let pB = f32(nb) * cosn / PI;
              let pL = f32(nl) * ndl * h.t * h.t / (aR * cosy);
              wB = pB / (pB + pL);
            }
            rad += sf.alb * C_SUN * (ndl * sv * wB);
          }
        }
        if (hasOrb) {
          let toO = u.emissivePos.xyz - hp;
          let d2 = dot(toO, toO);
          let dist = sqrt(d2);
          let ndlO = max(0.0, dot(sf.n, toO / max(dist, 1e-4)));
          if (ndlO > 0.001 && dist < 7.0) {
            rad += sf.alb * u.emissiveCol.rgb * (2.8 * ndlO * orbVisAtHit(hp, sf.n) / (0.32 + d2));
          }
        }
        if ((u.extra.z & 4u) != 0u) {
          // Multi-bounce: add the 2nd-bounce radiance carried by the relit radiance volume
          rad += max(sampleRadVol(hp) - sampleRadVolDirect(hp), vec3<f32>(0.0));
        }
        giSum += rad;
      }
    }
    tracedAO = visSum / f32(nb);
    tracedGI = giSum / f32(nb);
    avgHitDist = hitDistSum / f32(nb);

    // 2b) Sun bounce by resampled importance sampling of the reflective shadow map
    if (nl > 0u) {
      let M = max(u.light.x, 1u);
      let res = u.rsm.y;
      let ires = vec2<i32>(i32(res));
      let r1 = ign(px + vec2<f32>(5.0, 59.0));
      let r2 = ign(px + vec2<f32>(83.0, 3.0));
      var rng = pcg(gid.x * 1973u + gid.y * 9277u + frame * 26699u + u32(abs(u.sdfMin.w)) * 7919u + 1u);
      var sunSum = vec3<f32>(0.0);
      for (var li = 0u; li < 2u; li++) {
        if (li >= nl) { break; }
        var wsum = 0.0;
        var selC = vec3<f32>(0.0);
        var selP = 0.0;
        var selY = vec3<f32>(0.0);
        for (var k = 0u; k < 32u; k++) {
          if (k >= M) { break; }
          // R2 low-discrepancy sequence over the RSM, Cranley-Patterson rotated per pixel
          // (u32 fixed-point multiples of the plastic-number generators: exact at any frame index)
          let idx = (frame * nl + li) * M + k;
          let xi = fract(vec2<f32>(r1, r2) + vec2<f32>(f32(idx * 3242174889u), f32(idx * 2447445414u)) * 2.3283064365386963e-10);
          let tq = min(vec2<i32>(xi * res), ires - 1);
          let dk = textureLoad(rsmDepth, tq, 0);
          if (dk >= 0.99999) { continue; }
          let uvk = (vec2<f32>(tq) + 0.5) / res;
          let yk = u.rsmO.xyz + u.rsmU.xyz * uvk.x + u.rsmV.xyz * uvk.y + u.rsmD.xyz * dk;
          let v = yk - p;
          let d2 = dot(v, v);
          if (d2 > giR * giR || d2 < 1e-6) { continue; }
          let nk = textureLoad(rsmNor, tq, 0).xyz;
          let r = sqrt(d2);
          let wk = v / r;
          let cx = dot(n, wk);
          let cy = -dot(nk, wk);
          if (cx <= 1e-3 || cy <= 1e-3) { continue; }
          let ndlk = max(dot(nk, sDir), 1e-3);
          let ak = textureLoad(rsmAlb, tq, 0).rgb;
          let pB = f32(nb) * cx / PI;
          let pL = f32(nl) * ndlk * d2 / (aR * cy);
          let ck = ak * C_SUN * (ndlk * (cx / PI) * f32(nl) / (pB + pL));
          let pk = max(ck.r, max(ck.g, ck.b));
          if (pk <= 0.0) { continue; }
          wsum += pk;
          rng = pcg(rng);
          if (f32(rng) * 2.3283064365386963e-10 * wsum < pk) {
            selC = ck;
            selP = pk;
            selY = yk;
          }
        }
        if (selP > 0.0) {
          let v = selY - p;
          let r = length(v);
          let wk = v / r;
          let tV = r - 0.004;
          var occ = traceAny(origin, wk, tV, c0, dot(n, wk) >= minCosClear);
          if (!occ) { occ = dynAny(origin, wk, tV); }
          if (!occ) {
            sunSum += selC * (wsum / (selP * f32(M)));
          }
        }
      }
      tracedGI += sunSum / f32(nl);
    }
  }

  // 3) Commit to the SHaRC world-space hash cache + output half-res targets
  var finalAO = tracedAO;
  var finalGI = tracedGI;
  var hitFlag = 0.0;

  if (cacheHit) {
    atomicAdd(&stats[1], 1u);
    hitFlag = 1.0;
  } else {
    atomicAdd(&stats[0], 1u);
    if (useHash && slotFound != 0xFFFFFFFFu) {
      let addAO = u32(clamp(tracedAO, 0.0, 1.0) * 65535.0);
      let invS = 65535.0 / u.sunDirScale.w;
      let addR = u32(clamp(tracedGI.r * invS, 0.0, 65535.0));
      let addG = u32(clamp(tracedGI.g * invS, 0.0, 65535.0));
      let addB = u32(clamp(tracedGI.b * invS, 0.0, 65535.0));
      let prevAO = atomicAdd(&hashTable[slotFound].aoSum, addAO);
      let prevR = atomicAdd(&hashTable[slotFound].giR, addR);
      let prevG = atomicAdd(&hashTable[slotFound].giG, addG);
      let prevB = atomicAdd(&hashTable[slotFound].giB, addB);
      let prevCnt = atomicAdd(&hashTable[slotFound].count, 1u);
      atomicStore(&hashTable[slotFound].lastFrame, frame);
      let newCnt = prevCnt + 1u;
      let invN = 1.0 / (f32(newCnt) * 65535.0);
      finalAO = clamp(f32(prevAO + addAO) * invN, 0.0, 1.0);
      finalGI = vec3<f32>(f32(prevR + addR), f32(prevG + addG), f32(prevB + addB)) * (u.sunDirScale.w * invN);
    }
  }

  // Half-res direct sun + orb shadows (skipped completely once static shadows have converged)
  var sunSh = -1.0;
  var orbSh = -1.0;
  let traceShadows = (u.extra.z & 2u) != 0u;
  if (useGI && traceShadows) {
    sunSh = sdfSunShadow(p, n, normalize(u.sunDirScale.xyz), px, frame);
    if (dot(u.emissiveCol.rgb, u.emissiveCol.rgb) > 1e-4) {
      orbSh = sdfPointShadow(p, n, u.emissivePos.xyz, u.emissivePos.w, px, frame);
    } else {
      orbSh = 1.0;
    }
  }

  let normHit = clamp(avgHitDist / 4.0, 0.05, 1.0);
  textureStore(outAOGI, iq, vec4<f32>(finalGI, finalAO));
  textureStore(outMeta, iq, vec4<f32>(sunSh, orbSh, normHit, hitFlag));
}
`;

// Reflective shadow map + sun depth map (orthographic, rasterized from the sun).
// Depth-only at high resolution for exact hard sun visibility; albedo + geometric normal at low
// resolution as the pool of equal-flux virtual point lights sampled by the tracer.
export const RSM_WGSL = /* wgsl */`
struct RsmU {
  sunVP: mat4x4<f32>,
  sunDir: vec4<f32>,
  dynPosRad: array<vec4<f32>, 4>,
  dynColRough: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> u: RsmU;

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) col: vec3<f32>,
};
@vertex fn vs(@location(0) pos: vec3<f32>, @location(1) giCol: vec3<f32>) -> VOut {
  var o: VOut;
  o.clip = u.sunVP * vec4<f32>(pos, 1.0);
  o.wPos = pos;
  o.col = giCol;
  return o;
}
@vertex fn vsDyn(@location(0) pos: vec3<f32>, @builtin(instance_index) inst: u32) -> VOut {
  var o: VOut;
  let pr = u.dynPosRad[inst];
  let wpos = pr.xyz + pos * pr.w;
  o.clip = u.sunVP * vec4<f32>(wpos, 1.0);
  o.wPos = wpos;
  o.col = u.dynColRough[inst].rgb;
  return o;
}
struct FOut {
  @location(0) alb: vec4<f32>,
  @location(1) nor: vec4<f32>,
};
@fragment fn fs(i: VOut) -> FOut {
  var o: FOut;
  var gn = normalize(cross(dpdx(i.wPos), dpdy(i.wPos)));
  if (dot(gn, u.sunDir.xyz) < 0.0) { gn = -gn; }
  o.alb = vec4<f32>(i.col, 1.0);
  o.nor = vec4<f32>(gn, 1.0);
  return o;
}
@fragment fn fsDepth() {}
`;
