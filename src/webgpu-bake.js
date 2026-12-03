// In-Browser WebGPU Compute Exact-BVH SDF Baker:
// Evaluates exact closest point-to-triangle distance (Ericson 5.1.5) and signed parity (+Z raycast)
// against a global Dual-Child Quantized SAH BVH2, packing IEEE-754 binary16 directly into a GPU
// buffer and copying straight into a hardware-filtered r16float 3D GPUTexture (zero CPU readback).

const BAKE_SDF_WGSL = /* wgsl */`
struct BakeU {
  sdfMin: vec4<f32>,   // xyz=min, w=clip
  sdfSpan: vec4<f32>,  // xyz=span, w=0
  rootMin: vec4<f32>,  // xyz=bvhRootMin, w=0
  rootSpan: vec4<f32>, // xyz=bvhRootSpan, w=0
  dims: vec4<u32>,     // x=nx, y=ny, z=nz, w=nodeCount
  stride: vec4<u32>,   // x=rowU32Stride (padded to 256B / 4), y=0, z=0, w=0
};

@group(0) @binding(0) var<uniform> u: BakeU;
@group(0) @binding(1) var<storage, read> bvhNodes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> bvhTris: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outHalfPairs: array<u32>;

// Exact squared distance from point p to triangle (a, a+e1, a+e2) (Ericson 5.1.5)
fn triDist2(p: vec3<f32>, a: vec3<f32>, ab: vec3<f32>, ac: vec3<f32>) -> f32 {
  let b = a + ab;
  let c = a + ac;
  let ap = p - a;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return dot(ap, ap); }
  let bp = p - b;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return dot(bp, bp); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let v = d1 / (d1 - d3);
    let q = p - (a + ab * v);
    return dot(q, q);
  }
  let cp = p - c;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return dot(cp, cp); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let w = d2 / (d2 - d6);
    let q = p - (a + ac * w);
    return dot(q, q);
  }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    let q = p - (b + (c - b) * w);
    return dot(q, q);
  }
  let denom = 1.0 / (va + vb + vc);
  let v = vb * denom;
  let w = vc * denom;
  let q = p - (a + ab * v + ac * w);
  return dot(q, q);
}

fn boxDist2(p: vec3<f32>, nd: vec4<u32>, qMin: vec3<f32>, qScale: vec3<f32>) -> f32 {
  let lo = qMin + vec3<f32>(f32(nd.x & 0xFFFFu), f32(nd.x >> 16u), f32(nd.y & 0xFFFFu)) * qScale;
  let hi = qMin + vec3<f32>(f32(nd.y >> 16u), f32(nd.z & 0xFFFFu), f32(nd.z >> 16u)) * qScale;
  let d = max(max(lo - p, p - hi), vec3<f32>(0.0));
  return dot(d, d);
}

fn boxHitZ(p: vec3<f32>, nd: vec4<u32>, qMin: vec3<f32>, qScale: vec3<f32>) -> bool {
  let lo = qMin + vec3<f32>(f32(nd.x & 0xFFFFu), f32(nd.x >> 16u), f32(nd.y & 0xFFFFu)) * qScale;
  let hi = qMin + vec3<f32>(f32(nd.y >> 16u), f32(nd.z & 0xFFFFu), f32(nd.z >> 16u)) * qScale;
  return p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && hi.z >= p.z;
}

fn evalLeafDist(leafMeta: u32, p: vec3<f32>, bestD2: ptr<function, f32>) {
  let first = (leafMeta & 0x7FFFFFFFu) >> 3u;
  let count = leafMeta & 7u;
  for (var j = 0u; j < 7u; j++) {
    if (j >= count) { break; }
    let tri = (first + j) * 3u;
    let d2 = triDist2(p, bvhTris[tri].xyz, bvhTris[tri + 1u].xyz, bvhTris[tri + 2u].xyz);
    if (d2 < *bestD2) { *bestD2 = d2; }
  }
}

fn evalLeafSign(leafMeta: u32, p: vec3<f32>) -> i32 {
  let first = (leafMeta & 0x7FFFFFFFu) >> 3u;
  let count = leafMeta & 7u;
  var winding = 0;
  // Slightly jittered ray xy prevents exact vertex/edge ties on axis-aligned boxes
  let px = p.x + 1.37e-5;
  let py = p.y + 2.91e-5;
  for (var j = 0u; j < 7u; j++) {
    if (j >= count) { break; }
    let tri = (first + j) * 3u;
    let v0 = bvhTris[tri].xyz;
    let e1 = bvhTris[tri + 1u].xyz;
    let e2 = bvhTris[tri + 2u].xyz;
    let det = e1.x * e2.y - e1.y * e2.x;
    if (abs(det) < 1e-12) { continue; }
    let invD = 1.0 / det;
    let sx = px - v0.x;
    let sy = py - v0.y;
    let uu = (sx * e2.y - sy * e2.x) * invD;
    if (uu < 0.0 || uu > 1.0) { continue; }
    let vv = (e1.x * sy - e1.y * sx) * invD;
    if (vv < 0.0 || uu + vv > 1.0) { continue; }
    let tz = v0.z + uu * e1.z + vv * e2.z;
    if (tz > p.z) {
      winding += select(-1, 1, det > 0.0);
    }
  }
  return winding;
}

fn evalSignedDistance(p: vec3<f32>) -> f32 {
  let clip = u.sdfMin.w;
  let cnt = u.dims.w;
  if (cnt == 0u) { return clip; }
  let qMin = u.rootMin.xyz;
  let qScale = u.rootSpan.xyz * (1.0 / 65535.0);

  // 1) Closest point-to-triangle distance via BVH2
  var bestD2 = clip * clip;
  if (cnt == 1u) {
    let nd = bvhNodes[0u];
    if (boxDist2(p, nd, qMin, qScale) < bestD2) { evalLeafDist(nd.w, p, &bestD2); }
  } else {
    var stack: array<u32, 32>;
    var stackD: array<f32, 32>;
    var sp = 0u;
    var pair = 0u;
    for (var visit = 0u; visit < 2048u; visit++) {
      let ndL = bvhNodes[pair];
      let ndR = bvhNodes[pair + 1u];
      let dL = boxDist2(p, ndL, qMin, qScale);
      let dR = boxDist2(p, ndR, qMin, qScale);
      var goL = dL < bestD2;
      var goR = dR < bestD2;
      if (goL && (ndL.w & 0x80000000u) != 0u) {
        evalLeafDist(ndL.w, p, &bestD2);
        goL = false;
      }
      if (goR && (ndR.w & 0x80000000u) != 0u) {
        evalLeafDist(ndR.w, p, &bestD2);
        goR = false;
      }
      if (goL && dL >= bestD2) { goL = false; }
      if (goR && dR >= bestD2) { goR = false; }
      if (goL && goR) {
        if (dL <= dR) {
          if (sp < 32u) { stack[sp] = ndR.w; stackD[sp] = dR; sp += 1u; }
          pair = ndL.w;
        } else {
          if (sp < 32u) { stack[sp] = ndL.w; stackD[sp] = dL; sp += 1u; }
          pair = ndR.w;
        }
        continue;
      }
      if (goL) { pair = ndL.w; continue; }
      if (goR) { pair = ndR.w; continue; }
      var popped = false;
      while (sp > 0u) {
        sp -= 1u;
        if (stackD[sp] < bestD2) {
          pair = stack[sp];
          popped = true;
          break;
        }
      }
      if (!popped) { break; }
    }
  }

  let dist = sqrt(bestD2);
  // Outside the mesh AABB is always positive (exterior)
  if (any(p < qMin) || any(p > qMin + u.rootSpan.xyz)) {
    return dist;
  }

  // 2) Winding-number sign via +Z ray through BVH2
  var winding = 0;
  if (cnt == 1u) {
    let nd = bvhNodes[0u];
    if (boxHitZ(p, nd, qMin, qScale)) { winding += evalLeafSign(nd.w, p); }
  } else {
    var stack: array<u32, 32>;
    var sp = 0u;
    var pair = 0u;
    for (var visit = 0u; visit < 2048u; visit++) {
      let ndL = bvhNodes[pair];
      let ndR = bvhNodes[pair + 1u];
      var goL = boxHitZ(p, ndL, qMin, qScale);
      var goR = boxHitZ(p, ndR, qMin, qScale);
      if (goL && (ndL.w & 0x80000000u) != 0u) { winding += evalLeafSign(ndL.w, p); goL = false; }
      if (goR && (ndR.w & 0x80000000u) != 0u) { winding += evalLeafSign(ndR.w, p); goR = false; }
      if (goL && goR) {
        if (sp < 32u) { stack[sp] = ndR.w; sp += 1u; }
        pair = ndL.w;
        continue;
      }
      if (goL) { pair = ndL.w; continue; }
      if (goR) { pair = ndR.w; continue; }
      if (sp == 0u) { break; }
      sp -= 1u;
      pair = stack[sp];
    }
  }
  return select(dist, -dist, winding != 0);
}

// Each thread evaluates 2 adjacent X voxels and packs them into 1 u32 via pack2x16float
// so the output buffer copies directly via copyBufferToTexture into an r16float 3D texture.
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u.dims.x;
  let ny = u.dims.y;
  let nz = u.dims.z;
  let xPair = gid.x;
  let y = gid.y;
  let z = gid.z;
  if (xPair * 2u >= nx || y >= ny || z >= nz) { return; }

  let step = u.sdfSpan.xyz / vec3<f32>(f32(nx), f32(ny), f32(nz));
  let py = u.sdfMin.y + (f32(y) + 0.5) * step.y;
  let pz = u.sdfMin.z + (f32(z) + 0.5) * step.z;
  let px0 = u.sdfMin.x + (f32(xPair * 2u) + 0.5) * step.x;
  let px1 = u.sdfMin.x + (f32(xPair * 2u + 1u) + 0.5) * step.x;

  let d0 = evalSignedDistance(vec3<f32>(px0, py, pz));
  let d1 = select(u.sdfMin.w, evalSignedDistance(vec3<f32>(px1, py, pz)), xPair * 2u + 1u < nx);

  let outIdx = (z * ny + y) * u.stride.x + xPair;
  outHalfPairs[outIdx] = pack2x16float(vec2<f32>(d0, d1));
}
`;

export const BAKE_TIGHT_BRICKS_WGSL = /* wgsl */`
// Computes Hansson-Soderlund & Akenine-Moller (Eurographics 2023) Section 2 & 3 tight brick AABBs
// directly from the GPU-baked FP16 SDF buffer (zero CPU readback).
// Output: 1 vec2<u32> per brick (8 B):
//   w0 = qLoX | (qLoY << 8) | (qLoZ << 16) | (qHiX << 24)   (8-bit quantized local [0, 1], loX > hiX = empty)
//   w1 = qHiY | (qHiZ << 8) | (dSafeMm << 16)               (conservative empty-brick skip distance in mm)
struct BrickBakeU {
  sdfDims: vec4<u32>,    // x=nx, y=ny, z=nz, w=rowU32Stride
  brickDims: vec4<u32>,  // x=nbx, y=nby, z=nbz, w=B (brick size in dual cells)
  voxStep: vec4<f32>,    // xyz=voxel size, w=mode (0=blue EG2023, 1=green occupancy, 2=lipschitz)
};

@group(0) @binding(0) var<uniform> u: BrickBakeU;
@group(0) @binding(1) var<storage, read> halfPairs: array<u32>;
@group(0) @binding(2) var<storage, read_write> outBricks: array<vec2<u32>>;

fn loadSdf(x: u32, y: u32, z: u32) -> f32 {
  let idx = (z * u.sdfDims.y + y) * u.sdfDims.w + (x >> 1u);
  let pair = unpack2x16float(halfPairs[idx]);
  return select(pair.x, pair.y, (x & 1u) != 0u);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nbx = u.brickDims.x;
  let nby = u.brickDims.y;
  let nbz = u.brickDims.z;
  if (gid.x >= nbx || gid.y >= nby || gid.z >= nbz) { return; }

  let B = u.brickDims.w;
  let cxN = u.sdfDims.x - 1u;
  let cyN = u.sdfDims.y - 1u;
  let czN = u.sdfDims.z - 1u;
  let x0 = gid.x * B; let x1 = min(cxN, x0 + B);
  let y0 = gid.y * B; let y1 = min(cyN, y0 + B);
  let z0 = gid.z * B; let z1 = min(czN, z0 + B);

  let mode = u32(round(u.voxStep.w));
  let vox = u.voxStep.xyz;
  let halfDiag = 0.5 * length(vox);
  let eps16 = 0.002;
  let epsSafe = halfDiag + eps16;
  let rYZ = 0.5 * length(vox.yz);
  let rXZ = 0.5 * length(vox.xz);
  let rXY = 0.5 * length(vox.xy);

  var bLo = vec3<f32>(1e9);
  var bHi = vec3<f32>(-1e9);
  var minSdf = 1e9;

  for (var cz = z0; cz < z1; cz++) {
    for (var cy = y0; cy < y1; cy++) {
      for (var cx = x0; cx < x1; cx++) {
        let s000 = loadSdf(cx, cy, cz);
        let s100 = loadSdf(cx + 1u, cy, cz);
        let s010 = loadSdf(cx, cy + 1u, cz);
        let s110 = loadSdf(cx + 1u, cy + 1u, cz);
        let s001 = loadSdf(cx, cy, cz + 1u);
        let s101 = loadSdf(cx + 1u, cy, cz + 1u);
        let s011 = loadSdf(cx, cy + 1u, cz + 1u);
        let s111 = loadSdf(cx + 1u, cy + 1u, cz + 1u);

        let sMin = min(min(min(s000, s100), min(s010, s110)), min(min(s001, s101), min(s011, s111)));
        let sMax = max(max(max(s000, s100), max(s010, s110)), max(max(s001, s101), max(s011, s111)));
        minSdf = min(minSdf, sMin);

        var lo = vec3<f32>(0.0);
        var hi = vec3<f32>(1.0);
        if (mode == 2u) {
          if (sMin > epsSafe || sMax < -epsSafe) { continue; }
          let x0Mn = min(min(s000, s010), min(s001, s011)); let x0Mx = max(max(s000, s010), max(s001, s011));
          let x1Mn = min(min(s100, s110), min(s101, s111)); let x1Mx = max(max(s100, s110), max(s101, s111));
          let y0Mn = min(min(s000, s100), min(s001, s101)); let y0Mx = max(max(s000, s100), max(s001, s101));
          let y1Mn = min(min(s010, s110), min(s011, s111)); let y1Mx = max(max(s010, s110), max(s011, s111));
          let z0Mn = min(min(s000, s100), min(s010, s110)); let z0Mx = max(max(s000, s100), max(s010, s110));
          let z1Mn = min(min(s001, s101), min(s011, s111)); let z1Mx = max(max(s001, s101), max(s011, s111));
          let cX0 = select(select(0.0, max(0.0, -x0Mx - eps16), x0Mx < 0.0), max(0.0, x0Mn - eps16), x0Mn > 0.0);
          let cX1 = select(select(0.0, max(0.0, -x1Mx - eps16), x1Mx < 0.0), max(0.0, x1Mn - eps16), x1Mn > 0.0);
          let cY0 = select(select(0.0, max(0.0, -y0Mx - eps16), y0Mx < 0.0), max(0.0, y0Mn - eps16), y0Mn > 0.0);
          let cY1 = select(select(0.0, max(0.0, -y1Mx - eps16), y1Mx < 0.0), max(0.0, y1Mn - eps16), y1Mn > 0.0);
          let cZ0 = select(select(0.0, max(0.0, -z0Mx - eps16), z0Mx < 0.0), max(0.0, z0Mn - eps16), z0Mn > 0.0);
          let cZ1 = select(select(0.0, max(0.0, -z1Mx - eps16), z1Mx < 0.0), max(0.0, z1Mn - eps16), z1Mn > 0.0);
          lo = vec3<f32>(
            select(0.0, min(1.0, sqrt(max(0.0, cX0 * cX0 - rYZ * rYZ)) / vox.x), cX0 > rYZ),
            select(0.0, min(1.0, sqrt(max(0.0, cY0 * cY0 - rXZ * rXZ)) / vox.y), cY0 > rXZ),
            select(0.0, min(1.0, sqrt(max(0.0, cZ0 * cZ0 - rXY * rXY)) / vox.z), cZ0 > rXY),
          );
          hi = vec3<f32>(
            select(1.0, max(0.0, 1.0 - sqrt(max(0.0, cX1 * cX1 - rYZ * rYZ)) / vox.x), cX1 > rYZ),
            select(1.0, max(0.0, 1.0 - sqrt(max(0.0, cY1 * cY1 - rXZ * rXZ)) / vox.y), cY1 > rXZ),
            select(1.0, max(0.0, 1.0 - sqrt(max(0.0, cZ1 * cZ1 - rXY * rXY)) / vox.z), cZ1 > rXY),
          );
          if (any(lo > hi)) { continue; }
        } else {
          if (sMin > 0.0 || sMax < 0.0) { continue; }
          if (mode == 0u) {
            // Exact Hansson-Soderlund & Akenine-Moller (EG 2023) Section 2: Eq. (3) + Eq. (2)
            lo = vec3<f32>(
              select(1.0, 0.0, s000 == 0.0 || s010 == 0.0 || s001 == 0.0 || s011 == 0.0),
              select(1.0, 0.0, s000 == 0.0 || s100 == 0.0 || s001 == 0.0 || s101 == 0.0),
              select(1.0, 0.0, s000 == 0.0 || s100 == 0.0 || s010 == 0.0 || s110 == 0.0),
            );
            hi = vec3<f32>(
              select(0.0, 1.0, s100 == 0.0 || s110 == 0.0 || s101 == 0.0 || s111 == 0.0),
              select(0.0, 1.0, s010 == 0.0 || s110 == 0.0 || s011 == 0.0 || s111 == 0.0),
              select(0.0, 1.0, s001 == 0.0 || s101 == 0.0 || s011 == 0.0 || s111 == 0.0),
            );
            // 4 x-edges
            if (s000 * s100 <= 0.0 && s000 != s100) { let p = vec3<f32>(s000 / (s000 - s100), 0.0, 0.0); lo = min(lo, p); hi = max(hi, p); }
            if (s010 * s110 <= 0.0 && s010 != s110) { let p = vec3<f32>(s010 / (s010 - s110), 1.0, 0.0); lo = min(lo, p); hi = max(hi, p); }
            if (s001 * s101 <= 0.0 && s001 != s101) { let p = vec3<f32>(s001 / (s001 - s101), 0.0, 1.0); lo = min(lo, p); hi = max(hi, p); }
            if (s011 * s111 <= 0.0 && s011 != s111) { let p = vec3<f32>(s011 / (s011 - s111), 1.0, 1.0); lo = min(lo, p); hi = max(hi, p); }
            // 4 y-edges
            if (s000 * s010 <= 0.0 && s000 != s010) { let p = vec3<f32>(0.0, s000 / (s000 - s010), 0.0); lo = min(lo, p); hi = max(hi, p); }
            if (s100 * s110 <= 0.0 && s100 != s110) { let p = vec3<f32>(1.0, s100 / (s100 - s110), 0.0); lo = min(lo, p); hi = max(hi, p); }
            if (s001 * s011 <= 0.0 && s001 != s011) { let p = vec3<f32>(0.0, s001 / (s001 - s011), 1.0); lo = min(lo, p); hi = max(hi, p); }
            if (s101 * s111 <= 0.0 && s101 != s111) { let p = vec3<f32>(1.0, s101 / (s101 - s111), 1.0); lo = min(lo, p); hi = max(hi, p); }
            // 4 z-edges
            if (s000 * s001 <= 0.0 && s000 != s001) { let p = vec3<f32>(0.0, 0.0, s000 / (s000 - s001)); lo = min(lo, p); hi = max(hi, p); }
            if (s100 * s101 <= 0.0 && s100 != s101) { let p = vec3<f32>(1.0, 0.0, s100 / (s100 - s101)); lo = min(lo, p); hi = max(hi, p); }
            if (s010 * s011 <= 0.0 && s010 != s011) { let p = vec3<f32>(0.0, 1.0, s010 / (s010 - s011)); lo = min(lo, p); hi = max(hi, p); }
            if (s110 * s111 <= 0.0 && s110 != s111) { let p = vec3<f32>(1.0, 1.0, s110 / (s110 - s111)); lo = min(lo, p); hi = max(hi, p); }
            if (any(lo > hi)) { continue; }
          }
        }
        let base = vec3<f32>(f32(cx - x0), f32(cy - y0), f32(cz - z0));
        bLo = min(bLo, base + lo);
        bHi = max(bHi, base + hi);
      }
    }
  }

  let bid = (gid.z * nby + gid.y) * nbx + gid.x;
  if (bLo.x <= bHi.x) {
    let ext = vec3<f32>(f32(x1 - x0), f32(y1 - y0), f32(z1 - z0));
    let inv = vec3<f32>(255.0) / max(ext, vec3<f32>(1e-5));
    let ql = vec3<u32>(clamp(floor(bLo * inv), vec3<f32>(0.0), vec3<f32>(255.0)));
    let qh = max(ql, vec3<u32>(clamp(ceil(bHi * inv), vec3<f32>(0.0), vec3<f32>(255.0))));
    outBricks[bid] = vec2<u32>(ql.x | (ql.y << 8u) | (ql.z << 16u) | (qh.x << 24u), qh.y | (qh.z << 8u));
  } else {
    let dMm = u32(clamp(floor(max(0.0, minSdf - epsSafe) * 1000.0), 0.0, 65535.0));
    outBricks[bid] = vec2<u32>(255u, dMm << 16u);
  }
}
`;

const pipelineCache = new WeakMap();
const brickPipeCache = new WeakMap();

export async function bakeSDFOnGPU(device, globalBvh, { sdfMin, sdfSpan, sdfDims, clip = 1.5, tightBricks = false, brickSize = 4, brickMode = 'blue' }) {
  const t0 = performance.now();
  let pipe = pipelineCache.get(device);
  if (!pipe) {
    const mod = device.createShaderModule({ code: BAKE_SDF_WGSL });
    pipe = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
    pipelineCache.set(device, pipe);
  }

  const [nx, ny, nz] = sdfDims;
  // copyBufferToTexture requires bytesPerRow to be a multiple of 256
  const bytesPerRow = Math.ceil((nx * 2) / 256) * 256;
  const rowU32Stride = bytesPerRow / 4;
  const bufSize = bytesPerRow * ny * nz;

  const nodeData = globalBvh.uniforms.contactNodes.value.image.data;
  const triData  = globalBvh.uniforms.contactTriangles.value.image.data;
  const mkBuf = (arr) => {
    const b = device.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(b, 0, arr);
    return b;
  };
  const nodesBuf = mkBuf(nodeData);
  const trisBuf  = mkBuf(triData);
  const outBuf   = device.createBuffer({ size: bufSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  const rMin = globalBvh.uniforms.contactRootMin.value;
  const rSpan = globalBvh.uniforms.contactRootSpan.value;
  const uData = new ArrayBuffer(96);
  const uf = new Float32Array(uData), uu = new Uint32Array(uData);
  uf.set([sdfMin[0], sdfMin[1], sdfMin[2], clip], 0);
  uf.set([sdfSpan[0], sdfSpan[1], sdfSpan[2], 0], 4);
  uf.set([rMin.x, rMin.y, rMin.z, 0], 8);
  uf.set([rSpan.x, rSpan.y, rSpan.z, 0], 12);
  uu.set([nx, ny, nz, globalBvh.nodes], 16);
  uu.set([rowU32Stride, 0, 0, 0], 20);
  const uBuf = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uBuf, 0, uData);

  const bg = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uBuf } },
      { binding: 1, resource: { buffer: nodesBuf } },
      { binding: 2, resource: { buffer: trisBuf } },
      { binding: 3, resource: { buffer: outBuf } },
    ],
  });

  const sdfTex = device.createTexture({
    size: [nx, ny, nz],
    dimension: '3d',
    format: 'r16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });

  let brickBuf = null, brickUBuf = null, brickDims = null;
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(Math.ceil(nx / 2) / 4), Math.ceil(ny / 4), Math.ceil(nz / 4));
  pass.end();
  enc.copyBufferToTexture({ buffer: outBuf, bytesPerRow, rowsPerImage: ny }, { texture: sdfTex }, [nx, ny, nz]);

  if (tightBricks) {
    let bPipe = brickPipeCache.get(device);
    if (!bPipe) {
      const bMod = device.createShaderModule({ code: BAKE_TIGHT_BRICKS_WGSL });
      bPipe = device.createComputePipeline({ layout: 'auto', compute: { module: bMod, entryPoint: 'main' } });
      brickPipeCache.set(device, bPipe);
    }
    const B = brickSize | 0;
    const nbx = Math.ceil((nx - 1) / B), nby = Math.ceil((ny - 1) / B), nbz = Math.ceil((nz - 1) / B);
    brickDims = [nbx, nby, nbz];
    brickBuf = device.createBuffer({ size: Math.max(16, nbx * nby * nbz * 8), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const buData = new ArrayBuffer(48);
    const buu = new Uint32Array(buData), buf = new Float32Array(buData);
    buu.set([nx, ny, nz, rowU32Stride], 0);
    buu.set([nbx, nby, nbz, B], 4);
    const modeId = brickMode === 'green' ? 1 : (brickMode === 'lipschitz' ? 2 : 0);
    buf.set([sdfSpan[0] / nx, sdfSpan[1] / ny, sdfSpan[2] / nz, modeId], 8);
    brickUBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(brickUBuf, 0, buData);
    const bBG = device.createBindGroup({
      layout: bPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: brickUBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: { buffer: brickBuf } },
      ],
    });
    const bPass = enc.beginComputePass();
    bPass.setPipeline(bPipe);
    bPass.setBindGroup(0, bBG);
    bPass.dispatchWorkgroups(Math.ceil(nbx / 4), Math.ceil(nby / 4), Math.ceil(nbz / 4));
    bPass.end();
  }

  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();

  nodesBuf.destroy();
  trisBuf.destroy();
  outBuf.destroy();
  uBuf.destroy();
  if (brickUBuf) brickUBuf.destroy();

  return tightBricks
    ? { sdfTex, brickBuf, brickDims, brickSize, bakeMs: performance.now() - t0 }
    : { sdfTex, bakeMs: performance.now() - t0 };
}
