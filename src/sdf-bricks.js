// Tight Voxel & Brick AABBs and Quantized SAH Brick-BVH2 for Signed Distance Field Ray Tracing.
//
// Implements Hansson-Soderlund & Akenine-Moller (Eurographics 2023),
// "Tight Bounding Boxes for Voxels and Bricks in a Signed Distance Field Ray Tracer":
//   - Section 2 ('blue'): exact tight AABB of the trilinear zero-isosurface f(x,y,z) = 0 inside
//     each voxel via face-zero initialization (Eq. 3) and 12-edge linear zero-crossings (Eq. 2).
//   - Section 3 ('blue' / 'green'): per-brick tight AABB as the union of tight voxel AABBs ('blue')
//     or full occupied-voxel extents ('green', cheap occupancy-style bound).
//   - 'lipschitz': 100%-conservative pure-SDF 1-Lipschitz face-carved bound guaranteed to enclose
//     any exact triangle/point with d_exact(p) = 0 (zero misses on sharp corners & sub-voxel features).

export function halfToFloat(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7C00) >> 10;
  const f = h & 0x03FF;
  if (e === 0) return (s ? -1 : 1) * (f / 1024) * 6.103515625e-5; // 2^-14
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * (1 + f / 1024) * Math.pow(2, e - 15);
}

/**
 * Exact Section 2 tight AABB in [0, 1]^3 for a single trilinear SDF voxel with 8 corner values.
 * Returns null if the voxel contains no zero-crossing (all corners strictly > 0 or strictly < 0).
 */
export function computeTightVoxelAABB(s000, s100, s010, s110, s001, s101, s011, s111) {
  const sMin = Math.min(s000, s100, s010, s110, s001, s101, s011, s111);
  const sMax = Math.max(s000, s100, s010, s110, s001, s101, s011, s111);
  if (sMin > 0 || sMax < 0) return null;

  // Eq. (3): face-zero initialization handles exact zero corners and s0 == s1 == 0 edges safely.
  let lx = (s000 === 0 || s010 === 0 || s001 === 0 || s011 === 0) ? 0 : 1;
  let hx = (s100 === 0 || s110 === 0 || s101 === 0 || s111 === 0) ? 1 : 0;
  let ly = (s000 === 0 || s100 === 0 || s001 === 0 || s101 === 0) ? 0 : 1;
  let hy = (s010 === 0 || s110 === 0 || s011 === 0 || s111 === 0) ? 1 : 0;
  let lz = (s000 === 0 || s100 === 0 || s010 === 0 || s110 === 0) ? 0 : 1;
  let hz = (s001 === 0 || s101 === 0 || s011 === 0 || s111 === 0) ? 1 : 0;

  // Eq. (2): linear zero-crossings along the 12 voxel edges (when s0 * s1 <= 0 and s0 != s1).
  const addX = (a, b, y, z) => {
    if (a * b <= 0 && a !== b) {
      const t = a / (a - b);
      if (t < lx) lx = t; if (t > hx) hx = t;
      if (y < ly) ly = y; if (y > hy) hy = y;
      if (z < lz) lz = z; if (z > hz) hz = z;
    }
  };
  const addY = (a, b, x, z) => {
    if (a * b <= 0 && a !== b) {
      const t = a / (a - b);
      if (x < lx) lx = x; if (x > hx) hx = x;
      if (t < ly) ly = t; if (t > hy) hy = t;
      if (z < lz) lz = z; if (z > hz) hz = z;
    }
  };
  const addZ = (a, b, x, y) => {
    if (a * b <= 0 && a !== b) {
      const t = a / (a - b);
      if (x < lx) lx = x; if (x > hx) hx = x;
      if (y < ly) ly = y; if (y > hy) hy = y;
      if (t < lz) lz = t; if (t > hz) hz = t;
    }
  };

  addX(s000, s100, 0, 0); addX(s010, s110, 1, 0); addX(s001, s101, 0, 1); addX(s011, s111, 1, 1);
  addY(s000, s010, 0, 0); addY(s100, s110, 1, 0); addY(s001, s011, 0, 1); addY(s101, s111, 1, 1);
  addZ(s000, s001, 0, 0); addZ(s100, s101, 1, 0); addZ(s010, s011, 0, 1); addZ(s110, s111, 1, 1);

  if (lx > hx || ly > hy || lz > hz) return null;
  return [lx, ly, lz, hx, hy, hz];
}

function boxArea(dx, dy, dz) {
  return 2 * (dx * dy + dy * dz + dz * dx);
}

/**
 * Compute per-brick tight AABBs from a baked 3D SDF (FP16 Uint16Array or FP32 Float32Array).
 *
 * Dual cells (cx, cy, cz) in [0..nx-2, 0..ny-2, 0..nz-2] span adjacent voxel centers
 * [sdfMin + (c + 0.5) * vox, sdfMin + (c + 1.5) * vox] and are grouped into B^3 bricks.
 */
export function computeTightBrickAABBs(
  sdfData,
  sdfDims,
  sdfMin,
  sdfSpan,
  { brickSize = 4, mode = 'blue', eps16 = 0.002 } = {}
) {
  const t0 = performance.now();
  const [nx, ny, nz] = sdfDims;
  const B = brickSize | 0;
  if (B < 1) throw Error(`Invalid brickSize: ${brickSize}`);
  const vx = sdfSpan[0] / nx, vy = sdfSpan[1] / ny, vz = sdfSpan[2] / nz;

  const nVox = nx * ny * nz;
  let sdf;
  if (sdfData instanceof Float32Array) {
    sdf = sdfData;
  } else {
    sdf = new Float32Array(nVox);
    for (let i = 0; i < nVox; i++) sdf[i] = halfToFloat(sdfData[i]);
  }

  const cxN = nx - 1, cyN = ny - 1, czN = nz - 1;
  const nbx = Math.ceil(cxN / B), nby = Math.ceil(cyN / B), nbz = Math.ceil(czN / B);
  const totalBricks = nbx * nby * nbz;

  const loX = new Float32Array(totalBricks).fill(Infinity);
  const loY = new Float32Array(totalBricks).fill(Infinity);
  const loZ = new Float32Array(totalBricks).fill(Infinity);
  const hiX = new Float32Array(totalBricks).fill(-Infinity);
  const hiY = new Float32Array(totalBricks).fill(-Infinity);
  const hiZ = new Float32Array(totalBricks).fill(-Infinity);
  const minSdf = new Float32Array(totalBricks).fill(Infinity);

  const halfDiag = 0.5 * Math.hypot(vx, vy, vz);
  const epsSafe = halfDiag + eps16;
  const rYZ = 0.5 * Math.hypot(vy, vz);
  const rXZ = 0.5 * Math.hypot(vx, vz);
  const rXY = 0.5 * Math.hypot(vx, vy);

  const strideY = nx, strideZ = nx * ny;
  for (let cz = 0; cz < czN; cz++) {
    const bz = (cz / B) | 0;
    const zOff0 = cz * strideZ, zOff1 = (cz + 1) * strideZ;
    for (let cy = 0; cy < cyN; cy++) {
      const by = (cy / B) | 0;
      const yOff0 = cy * strideY, yOff1 = (cy + 1) * strideY;
      const p00 = zOff0 + yOff0, p01 = zOff0 + yOff1;
      const p10 = zOff1 + yOff0, p11 = zOff1 + yOff1;
      const bRow = (bz * nby + by) * nbx;

      for (let cx = 0; cx < cxN; cx++) {
        const s000 = sdf[p00 + cx], s100 = sdf[p00 + cx + 1];
        const s010 = sdf[p01 + cx], s110 = sdf[p01 + cx + 1];
        const s001 = sdf[p10 + cx], s101 = sdf[p10 + cx + 1];
        const s011 = sdf[p11 + cx], s111 = sdf[p11 + cx + 1];
        const sMin = Math.min(s000, s100, s010, s110, s001, s101, s011, s111);
        const sMax = Math.max(s000, s100, s010, s110, s001, s101, s011, s111);
        const bid = bRow + ((cx / B) | 0);
        if (sMin < minSdf[bid]) minSdf[bid] = sMin;

        let lx = 0, ly = 0, lz = 0, hx = 1, hy = 1, hz = 1;

        if (mode === 'lipschitz') {
          if (sMin > epsSafe || sMax < -epsSafe) continue;
          const clr = (mn, mx) => (mn > 0 ? Math.max(0, mn - eps16) : (mx < 0 ? Math.max(0, -mx - eps16) : 0));
          const cX0 = clr(Math.min(s000, s010, s001, s011), Math.max(s000, s010, s001, s011));
          const cX1 = clr(Math.min(s100, s110, s101, s111), Math.max(s100, s110, s101, s111));
          const cY0 = clr(Math.min(s000, s100, s001, s101), Math.max(s000, s100, s001, s101));
          const cY1 = clr(Math.min(s010, s110, s011, s111), Math.max(s010, s110, s011, s111));
          const cZ0 = clr(Math.min(s000, s100, s010, s110), Math.max(s000, s100, s010, s110));
          const cZ1 = clr(Math.min(s001, s101, s011, s111), Math.max(s001, s101, s011, s111));
          lx = cX0 > rYZ ? Math.min(1, Math.sqrt(cX0 * cX0 - rYZ * rYZ) / vx) : 0;
          hx = cX1 > rYZ ? Math.max(0, 1 - Math.sqrt(cX1 * cX1 - rYZ * rYZ) / vx) : 1;
          if (lx > hx) continue;
          ly = cY0 > rXZ ? Math.min(1, Math.sqrt(cY0 * cY0 - rXZ * rXZ) / vy) : 0;
          hy = cY1 > rXZ ? Math.max(0, 1 - Math.sqrt(cY1 * cY1 - rXZ * rXZ) / vy) : 1;
          if (ly > hy) continue;
          lz = cZ0 > rXY ? Math.min(1, Math.sqrt(cZ0 * cZ0 - rXY * rXY) / vz) : 0;
          hz = cZ1 > rXY ? Math.max(0, 1 - Math.sqrt(cZ1 * cZ1 - rXY * rXY) / vz) : 1;
          if (lz > hz) continue;
        } else {
          if (sMin > 0 || sMax < 0) continue;
          if (mode === 'blue') {
            lx = (s000 === 0 || s010 === 0 || s001 === 0 || s011 === 0) ? 0 : 1;
            hx = (s100 === 0 || s110 === 0 || s101 === 0 || s111 === 0) ? 1 : 0;
            ly = (s000 === 0 || s100 === 0 || s001 === 0 || s101 === 0) ? 0 : 1;
            hy = (s010 === 0 || s110 === 0 || s011 === 0 || s111 === 0) ? 1 : 0;
            lz = (s000 === 0 || s100 === 0 || s010 === 0 || s110 === 0) ? 0 : 1;
            hz = (s001 === 0 || s101 === 0 || s011 === 0 || s111 === 0) ? 1 : 0;
            const addX = (a, b, y, z) => {
              if (a * b <= 0 && a !== b) {
                const t = a / (a - b);
                if (t < lx) lx = t; if (t > hx) hx = t;
                if (y < ly) ly = y; if (y > hy) hy = y;
                if (z < lz) lz = z; if (z > hz) hz = z;
              }
            };
            const addY = (a, b, x, z) => {
              if (a * b <= 0 && a !== b) {
                const t = a / (a - b);
                if (x < lx) lx = x; if (x > hx) hx = x;
                if (t < ly) ly = t; if (t > hy) hy = t;
                if (z < lz) lz = z; if (z > hz) hz = z;
              }
            };
            const addZ = (a, b, x, y) => {
              if (a * b <= 0 && a !== b) {
                const t = a / (a - b);
                if (x < lx) lx = x; if (x > hx) hx = x;
                if (y < ly) ly = y; if (y > hy) hy = y;
                if (t < lz) lz = t; if (t > hz) hz = t;
              }
            };
            addX(s000, s100, 0, 0); addX(s010, s110, 1, 0); addX(s001, s101, 0, 1); addX(s011, s111, 1, 1);
            addY(s000, s010, 0, 0); addY(s100, s110, 1, 0); addY(s001, s011, 0, 1); addY(s101, s111, 1, 1);
            addZ(s000, s001, 0, 0); addZ(s100, s101, 1, 0); addZ(s010, s011, 0, 1); addZ(s110, s111, 1, 1);
            if (lx > hx || ly > hy || lz > hz) continue;
          }
        }

        const wx0 = sdfMin[0] + (cx + 0.5 + lx) * vx, wx1 = sdfMin[0] + (cx + 0.5 + hx) * vx;
        const wy0 = sdfMin[1] + (cy + 0.5 + ly) * vy, wy1 = sdfMin[1] + (cy + 0.5 + hy) * vy;
        const wz0 = sdfMin[2] + (cz + 0.5 + lz) * vz, wz1 = sdfMin[2] + (cz + 0.5 + hz) * vz;
        if (wx0 < loX[bid]) loX[bid] = wx0; if (wx1 > hiX[bid]) hiX[bid] = wx1;
        if (wy0 < loY[bid]) loY[bid] = wy0; if (wy1 > hiY[bid]) hiY[bid] = wy1;
        if (wz0 < loZ[bid]) loZ[bid] = wz0; if (wz1 > hiZ[bid]) hiZ[bid] = wz1;
      }
    }
  }

  // Pack dense vec2<u32> brick grid + occupied brick list + surface-area/volume reduction stats
  const packedGrid = new Uint32Array(totalBricks * 2);
  const occLoX = [], occLoY = [], occLoZ = [], occHiX = [], occHiY = [], occHiZ = [], occCoords = [];
  let fullArea = 0, tightArea = 0, fullVol = 0, tightVol = 0;

  for (let bz = 0; bz < nbz; bz++) {
    const fz0 = sdfMin[2] + (bz * B + 0.5) * vz;
    const fz1 = sdfMin[2] + (Math.min(czN, (bz + 1) * B) + 0.5) * vz;
    const dzF = fz1 - fz0;
    for (let by = 0; by < nby; by++) {
      const fy0 = sdfMin[1] + (by * B + 0.5) * vy;
      const fy1 = sdfMin[1] + (Math.min(cyN, (by + 1) * B) + 0.5) * vy;
      const dyF = fy1 - fy0;
      const bRow = (bz * nby + by) * nbx;
      for (let bx = 0; bx < nbx; bx++) {
        const bid = bRow + bx;
        if (loX[bid] > hiX[bid]) {
          // Empty brick: loX=255 > hiX=0, store conservative dSafe in mm in upper 16 bits of word 1
          const dSafe = Math.max(0, minSdf[bid] - epsSafe);
          const dMm = Math.max(0, Math.min(65535, Math.floor(dSafe * 1000)));
          packedGrid[bid * 2] = 255;
          packedGrid[bid * 2 + 1] = dMm << 16;
          continue;
        }
        const fx0 = sdfMin[0] + (bx * B + 0.5) * vx;
        const fx1 = sdfMin[0] + (Math.min(cxN, (bx + 1) * B) + 0.5) * vx;
        const dxF = fx1 - fx0;

        const blx = mode === 'red' ? fx0 : loX[bid];
        const bly = mode === 'red' ? fy0 : loY[bid];
        const blz = mode === 'red' ? fz0 : loZ[bid];
        const bhx = mode === 'red' ? fx1 : hiX[bid];
        const bhy = mode === 'red' ? fy1 : hiY[bid];
        const bhz = mode === 'red' ? fz1 : hiZ[bid];

        occLoX.push(blx); occLoY.push(bly); occLoZ.push(blz);
        occHiX.push(bhx); occHiY.push(bhy); occHiZ.push(bhz);
        occCoords.push(bx, by, bz);

        fullArea += boxArea(dxF, dyF, dzF);
        tightArea += boxArea(bhx - blx, bhy - bly, bhz - blz);
        fullVol += dxF * dyF * dzF;
        tightVol += (bhx - blx) * (bhy - bly) * (bhz - blz);

        const invX = 255 / Math.max(dxF, 1e-8);
        const invY = 255 / Math.max(dyF, 1e-8);
        const invZ = 255 / Math.max(dzF, 1e-8);
        const qx0 = Math.max(0, Math.min(255, Math.floor((blx - fx0) * invX)));
        const qy0 = Math.max(0, Math.min(255, Math.floor((bly - fy0) * invY)));
        const qz0 = Math.max(0, Math.min(255, Math.floor((blz - fz0) * invZ)));
        const qx1 = Math.max(qx0, Math.min(255, Math.ceil((bhx - fx0) * invX)));
        const qy1 = Math.max(qy0, Math.min(255, Math.ceil((bhy - fy0) * invY)));
        const qz1 = Math.max(qz0, Math.min(255, Math.ceil((bhz - fz0) * invZ)));
        packedGrid[bid * 2] = qx0 | (qy0 << 8) | (qz0 << 16) | (qx1 << 24);
        packedGrid[bid * 2 + 1] = qy1 | (qz1 << 8);
      }
    }
  }

  return {
    mode,
    brickSize: B,
    brickDims: [nbx, nby, nbz],
    brickOrigin: [sdfMin[0] + 0.5 * vx, sdfMin[1] + 0.5 * vy, sdfMin[2] + 0.5 * vz],
    brickWorldSize: [B * vx, B * vy, B * vz],
    packedGrid,
    occupied: {
      count: occLoX.length,
      loX: Float32Array.from(occLoX),
      loY: Float32Array.from(occLoY),
      loZ: Float32Array.from(occLoZ),
      hiX: Float32Array.from(occHiX),
      hiY: Float32Array.from(occHiY),
      hiZ: Float32Array.from(occHiZ),
      coords: Uint16Array.from(occCoords),
    },
    stats: {
      totalBricks,
      occupiedBricks: occLoX.length,
      fullArea,
      tightArea,
      areaReductionPct: fullArea > 0 ? 100 * (1 - tightArea / fullArea) : 0,
      fullVol,
      tightVol,
      volReductionPct: fullVol > 0 ? 100 * (1 - tightVol / fullVol) : 0,
      buildMs: performance.now() - t0,
    },
  };
}

/**
 * Build a Dual-Child Quantized SAH BVH2 (16 B/node RGBA32UI) over the occupied tight brick AABBs,
 * matching the SBS architecture of Hansson-Soderlund & Akenine-Moller (EG 2023).
 * Leaf nodes have bit 31 set in word.w, with bits 0..30 storing the occupied brick index.
 */
export function buildTightBrickBVH(sdfData, sdfDims, sdfMin, sdfSpan, opts = {}) {
  const t0 = performance.now();
  const bricks = computeTightBrickAABBs(sdfData, sdfDims, sdfMin, sdfSpan, opts);
  const { count: N, loX: pLoX, loY: pLoY, loZ: pLoZ, hiX: pHiX, hiY: pHiY, hiZ: pHiZ } = bricks.occupied;

  if (N === 0) {
    return {
      ...bricks,
      nodes: new Uint32Array(4),
      nodeCount: 0,
      rootMin: [0, 0, 0],
      rootSpan: [1, 1, 1],
      bvhBuildMs: performance.now() - t0,
    };
  }

  const pCenX = new Float32Array(N), pCenY = new Float32Array(N), pCenZ = new Float32Array(N);
  const idx = new Int32Array(N);
  let rLoX = Infinity, rLoY = Infinity, rLoZ = Infinity;
  let rHiX = -Infinity, rHiY = -Infinity, rHiZ = -Infinity;
  for (let i = 0; i < N; i++) {
    idx[i] = i;
    pCenX[i] = 0.5 * (pLoX[i] + pHiX[i]);
    pCenY[i] = 0.5 * (pLoY[i] + pHiY[i]);
    pCenZ[i] = 0.5 * (pLoZ[i] + pHiZ[i]);
    if (pLoX[i] < rLoX) rLoX = pLoX[i]; if (pHiX[i] > rHiX) rHiX = pHiX[i];
    if (pLoY[i] < rLoY) rLoY = pLoY[i]; if (pHiY[i] > rHiY) rHiY = pHiY[i];
    if (pLoZ[i] < rLoZ) rLoZ = pLoZ[i]; if (pHiZ[i] > rHiZ) rHiZ = pHiZ[i];
  }
  const rSpanX = Math.max(rHiX - rLoX, 1e-4);
  const rSpanY = Math.max(rHiY - rLoY, 1e-4);
  const rSpanZ = Math.max(rHiZ - rLoZ, 1e-4);
  const invSX = 65535 / rSpanX, invSY = 65535 / rSpanY, invSZ = 65535 / rSpanZ;

  const nodes = new Uint32Array(Math.max(4, N * 2) * 4);
  let nodeLen = 0;
  const BINS = 8;
  const bLoX = new Float32Array(BINS), bLoY = new Float32Array(BINS), bLoZ = new Float32Array(BINS);
  const bHiX = new Float32Array(BINS), bHiY = new Float32Array(BINS), bHiZ = new Float32Array(BINS);
  const bCnt = new Int32Array(BINS), rArea = new Float32Array(BINS), rCnt = new Int32Array(BINS);

  function packNode(slot, lx, ly, lz, hx, hy, hz, meta) {
    const qx0 = Math.max(0, Math.min(65535, Math.floor((lx - rLoX) * invSX)));
    const qy0 = Math.max(0, Math.min(65535, Math.floor((ly - rLoY) * invSY)));
    const qz0 = Math.max(0, Math.min(65535, Math.floor((lz - rLoZ) * invSZ)));
    const qx1 = Math.max(qx0, Math.min(65535, Math.ceil((hx - rLoX) * invSX)));
    const qy1 = Math.max(qy0, Math.min(65535, Math.ceil((hy - rLoY) * invSY)));
    const qz1 = Math.max(qz0, Math.min(65535, Math.ceil((hz - rLoZ) * invSZ)));
    nodes[slot * 4]     = qx0 | (qy0 << 16);
    nodes[slot * 4 + 1] = qz0 | (qx1 << 16);
    nodes[slot * 4 + 2] = qy1 | (qz1 << 16);
    nodes[slot * 4 + 3] = meta >>> 0;
  }

  function computeBounds(s, e) {
    let lx = Infinity, ly = Infinity, lz = Infinity, hx = -Infinity, hy = -Infinity, hz = -Infinity;
    let clx = Infinity, cly = Infinity, clz = Infinity, chx = -Infinity, chy = -Infinity, chz = -Infinity;
    for (let i = s; i < e; i++) {
      const k = idx[i];
      if (pLoX[k] < lx) lx = pLoX[k]; if (pLoY[k] < ly) ly = pLoY[k]; if (pLoZ[k] < lz) lz = pLoZ[k];
      if (pHiX[k] > hx) hx = pHiX[k]; if (pHiY[k] > hy) hy = pHiY[k]; if (pHiZ[k] > hz) hz = pHiZ[k];
      if (pCenX[k] < clx) clx = pCenX[k]; if (pCenY[k] < cly) cly = pCenY[k]; if (pCenZ[k] < clz) clz = pCenZ[k];
      if (pCenX[k] > chx) chx = pCenX[k]; if (pCenY[k] > chy) chy = pCenY[k]; if (pCenZ[k] > chz) chz = pCenZ[k];
    }
    return { lx, ly, lz, hx, hy, hz, clx, cly, clz, chx, chy, chz };
  }

  function buildPair(s, e, b) {
    let bestCost = Infinity, bestAx = -1, bestBin = 0;
    const cMin = [b.clx, b.cly, b.clz], cMax = [b.chx, b.chy, b.chz];
    const pCen = [pCenX, pCenY, pCenZ];
    for (let ax = 0; ax < 3; ax++) {
      const ext = cMax[ax] - cMin[ax];
      if (ext < 1e-6) continue;
      bLoX.fill(Infinity); bLoY.fill(Infinity); bLoZ.fill(Infinity);
      bHiX.fill(-Infinity); bHiY.fill(-Infinity); bHiZ.fill(-Infinity);
      bCnt.fill(0);
      const sc = BINS / ext, loA = cMin[ax], cenA = pCen[ax];
      for (let i = s; i < e; i++) {
        const k = idx[i];
        const bi = Math.min(BINS - 1, Math.max(0, Math.floor((cenA[k] - loA) * sc)));
        bCnt[bi]++;
        if (pLoX[k] < bLoX[bi]) bLoX[bi] = pLoX[k]; if (pLoY[k] < bLoY[bi]) bLoY[bi] = pLoY[k]; if (pLoZ[k] < bLoZ[bi]) bLoZ[bi] = pLoZ[k];
        if (pHiX[k] > bHiX[bi]) bHiX[bi] = pHiX[k]; if (pHiY[k] > bHiY[bi]) bHiY[bi] = pHiY[k]; if (pHiZ[k] > bHiZ[bi]) bHiZ[bi] = pHiZ[k];
      }
      let lx = Infinity, ly = Infinity, lz = Infinity, hx = -Infinity, hy = -Infinity, hz = -Infinity, c = 0;
      for (let bi = BINS - 1; bi > 0; bi--) {
        c += bCnt[bi];
        if (bCnt[bi] > 0) {
          if (bLoX[bi] < lx) lx = bLoX[bi]; if (bLoY[bi] < ly) ly = bLoY[bi]; if (bLoZ[bi] < lz) lz = bLoZ[bi];
          if (bHiX[bi] > hx) hx = bHiX[bi]; if (bHiY[bi] > hy) hy = bHiY[bi]; if (bHiZ[bi] > hz) hz = bHiZ[bi];
        }
        rCnt[bi] = c;
        rArea[bi] = c ? ((hx - lx) * (hy - ly) + (hy - ly) * (hz - lz) + (hz - lz) * (hx - lx)) : 0;
      }
      lx = Infinity; ly = Infinity; lz = Infinity; hx = -Infinity; hy = -Infinity; hz = -Infinity; c = 0;
      for (let bi = 0; bi < BINS - 1; bi++) {
        c += bCnt[bi];
        if (bCnt[bi] > 0) {
          if (bLoX[bi] < lx) lx = bLoX[bi]; if (bLoY[bi] < ly) ly = bLoY[bi]; if (bLoZ[bi] < lz) lz = bLoZ[bi];
          if (bHiX[bi] > hx) hx = bHiX[bi]; if (bHiY[bi] > hy) hy = bHiY[bi]; if (bHiZ[bi] > hz) hz = bHiZ[bi];
        }
        if (!c || !rCnt[bi + 1]) continue;
        const la = (hx - lx) * (hy - ly) + (hy - ly) * (hz - lz) + (hz - lz) * (hx - lx);
        const cost = la * c + rArea[bi + 1] * rCnt[bi + 1];
        if (cost < bestCost) { bestCost = cost; bestAx = ax; bestBin = bi + 1; }
      }
    }
    let mid = (s + e) >> 1;
    if (bestAx >= 0) {
      const ext = cMax[bestAx] - cMin[bestAx], sc = BINS / ext, loA = cMin[bestAx], cenA = pCen[bestAx];
      let i = s, j = e;
      while (true) {
        while (i < j && Math.min(BINS - 1, Math.floor((cenA[idx[i]] - loA) * sc)) < bestBin) i++;
        while (i < j && !(Math.min(BINS - 1, Math.floor((cenA[idx[j - 1]] - loA) * sc)) < bestBin)) j--;
        if (i >= j) break;
        const tmp = idx[i]; idx[i] = idx[j - 1]; idx[j - 1] = tmp;
        i++; j--;
      }
      if (i > s && i < e) mid = i;
    }
    const pairSlot = nodeLen;
    nodeLen += 2;
    const bL = computeBounds(s, mid), bR = computeBounds(mid, e);
    const metaL = (mid - s === 1) ? (0x80000000 | idx[s]) : buildPair(s, mid, bL);
    const metaR = (e - mid === 1) ? (0x80000000 | idx[mid]) : buildPair(mid, e, bR);
    packNode(pairSlot, bL.lx, bL.ly, bL.lz, bL.hx, bL.hy, bL.hz, metaL);
    packNode(pairSlot + 1, bR.lx, bR.ly, bR.lz, bR.hx, bR.hy, bR.hz, metaR);
    return pairSlot;
  }

  if (N === 1) {
    nodeLen = 1;
    packNode(0, pLoX[0], pLoY[0], pLoZ[0], pHiX[0], pHiY[0], pHiZ[0], 0x80000000);
  } else {
    buildPair(0, N, computeBounds(0, N));
  }

  return {
    ...bricks,
    nodes: nodes.subarray(0, nodeLen * 4),
    nodeCount: nodeLen,
    rootMin: [rLoX, rLoY, rLoZ],
    rootSpan: [rSpanX, rSpanY, rSpanZ],
    bvhBuildMs: performance.now() - t0,
  };
}

const BRICK_MAP_MAGIC = 0x42545346; // "FSTB"
const BRICK_MODE_NAMES = ['blue', 'green', 'lipschitz'];

/**
 * Parse a version-2 sparse brick map exported by `bake-sdf --brick-out` ("FSTB" header).
 * Accepts an ArrayBuffer or Uint8Array / Node Buffer.
 */
export function parseBrickMap(input) {
  const bytes = input instanceof Uint8Array
    ? input
    : new Uint8Array(input.buffer ?? input, input.byteOffset ?? 0, input.byteLength);
  if (bytes.byteLength < 44) throw Error('Brick map buffer too small (< 44 B header)');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  const version = dv.getUint32(4, true);
  if (magic !== BRICK_MAP_MAGIC || version !== 2) {
    throw Error(`Unsupported brick map header (magic=0x${magic.toString(16)}, version=${version})`);
  }
  const res = [dv.getUint32(8, true), dv.getUint32(12, true), dv.getUint32(16, true)];
  const brickDims = [dv.getUint32(20, true), dv.getUint32(24, true), dv.getUint32(28, true)];
  const brickSize = dv.getUint32(32, true);
  const modeId = dv.getUint32(36, true);
  const activeBricks = dv.getUint32(40, true);

  const nBricks = brickDims[0] * brickDims[1] * brickDims[2];
  const samplesPerBrick = (brickSize + 1) ** 3;
  const offIndir = 44;
  const offAABBs = offIndir + nBricks * 4;
  const offBricks = offAABBs + activeBricks * 24;
  const expectedBytes = offBricks + activeBricks * samplesPerBrick * 2;
  if (bytes.byteLength < expectedBytes) {
    throw Error(`Truncated brick map: got ${bytes.byteLength} B, expected ${expectedBytes} B`);
  }

  // Copy slices so returned typed arrays are 4-byte aligned regardless of input byteOffset.
  const indir = new Uint32Array(bytes.slice(offIndir, offAABBs).buffer);
  const tightAABBs = new Float32Array(bytes.slice(offAABBs, offBricks).buffer);
  const bricks = new Uint16Array(bytes.slice(offBricks, expectedBytes).buffer);
  return {
    res,
    brickDims,
    brickSize,
    mode: BRICK_MODE_NAMES[modeId] || 'blue',
    activeBricks,
    samplesPerBrick,
    indir,
    tightAABBs,
    bricks,
  };
}

/**
 * Build a Dual-Child Quantized SAH Brick-BVH2 directly from a parsed FSTB v2 brick map's
 * pre-baked tight AABBs (zero SDF scanning at load time).
 */
export function buildBrickBVHFromMap(brickMap) {
  const t0 = performance.now();
  const N = brickMap.activeBricks;
  const aabb = brickMap.tightAABBs;
  if (N === 0) {
    return {
      nodes: new Uint32Array(4),
      nodeCount: 0,
      activeBricks: 0,
      rootMin: [0, 0, 0],
      rootSpan: [1, 1, 1],
      bvhBuildMs: performance.now() - t0,
    };
  }

  const pLoX = new Float32Array(N), pLoY = new Float32Array(N), pLoZ = new Float32Array(N);
  const pHiX = new Float32Array(N), pHiY = new Float32Array(N), pHiZ = new Float32Array(N);
  const pCenX = new Float32Array(N), pCenY = new Float32Array(N), pCenZ = new Float32Array(N);
  const idx = new Int32Array(N);
  let rLoX = Infinity, rLoY = Infinity, rLoZ = Infinity;
  let rHiX = -Infinity, rHiY = -Infinity, rHiZ = -Infinity;
  for (let i = 0; i < N; i++) {
    const o = i * 6;
    const lx = aabb[o], ly = aabb[o + 1], lz = aabb[o + 2];
    const hx = aabb[o + 3], hy = aabb[o + 4], hz = aabb[o + 5];
    idx[i] = i;
    pLoX[i] = lx; pLoY[i] = ly; pLoZ[i] = lz;
    pHiX[i] = hx; pHiY[i] = hy; pHiZ[i] = hz;
    pCenX[i] = 0.5 * (lx + hx); pCenY[i] = 0.5 * (ly + hy); pCenZ[i] = 0.5 * (lz + hz);
    if (lx < rLoX) rLoX = lx; if (hx > rHiX) rHiX = hx;
    if (ly < rLoY) rLoY = ly; if (hy > rHiY) rHiY = hy;
    if (lz < rLoZ) rLoZ = lz; if (hz > rHiZ) rHiZ = hz;
  }

  const rSpanX = Math.max(rHiX - rLoX, 1e-4);
  const rSpanY = Math.max(rHiY - rLoY, 1e-4);
  const rSpanZ = Math.max(rHiZ - rLoZ, 1e-4);
  const invSX = 65535 / rSpanX, invSY = 65535 / rSpanY, invSZ = 65535 / rSpanZ;
  const nodes = new Uint32Array(Math.max(4, N * 2) * 4);
  let nodeLen = 0;
  const BINS = 8;
  const bLoX = new Float32Array(BINS), bLoY = new Float32Array(BINS), bLoZ = new Float32Array(BINS);
  const bHiX = new Float32Array(BINS), bHiY = new Float32Array(BINS), bHiZ = new Float32Array(BINS);
  const bCnt = new Int32Array(BINS), rArea = new Float32Array(BINS), rCnt = new Int32Array(BINS);

  function packNode(slot, lx, ly, lz, hx, hy, hz, meta) {
    const qx0 = Math.max(0, Math.min(65535, Math.floor((lx - rLoX) * invSX)));
    const qy0 = Math.max(0, Math.min(65535, Math.floor((ly - rLoY) * invSY)));
    const qz0 = Math.max(0, Math.min(65535, Math.floor((lz - rLoZ) * invSZ)));
    const qx1 = Math.max(qx0, Math.min(65535, Math.ceil((hx - rLoX) * invSX)));
    const qy1 = Math.max(qy0, Math.min(65535, Math.ceil((hy - rLoY) * invSY)));
    const qz1 = Math.max(qz0, Math.min(65535, Math.ceil((hz - rLoZ) * invSZ)));
    nodes[slot * 4]     = qx0 | (qy0 << 16);
    nodes[slot * 4 + 1] = qz0 | (qx1 << 16);
    nodes[slot * 4 + 2] = qy1 | (qz1 << 16);
    nodes[slot * 4 + 3] = meta >>> 0;
  }
  function computeBounds(s, e) {
    let lx = Infinity, ly = Infinity, lz = Infinity, hx = -Infinity, hy = -Infinity, hz = -Infinity;
    let clx = Infinity, cly = Infinity, clz = Infinity, chx = -Infinity, chy = -Infinity, chz = -Infinity;
    for (let i = s; i < e; i++) {
      const k = idx[i];
      if (pLoX[k] < lx) lx = pLoX[k]; if (pLoY[k] < ly) ly = pLoY[k]; if (pLoZ[k] < lz) lz = pLoZ[k];
      if (pHiX[k] > hx) hx = pHiX[k]; if (pHiY[k] > hy) hy = pHiY[k]; if (pHiZ[k] > hz) hz = pHiZ[k];
      if (pCenX[k] < clx) clx = pCenX[k]; if (pCenY[k] < cly) cly = pCenY[k]; if (pCenZ[k] < clz) clz = pCenZ[k];
      if (pCenX[k] > chx) chx = pCenX[k]; if (pCenY[k] > chy) chy = pCenY[k]; if (pCenZ[k] > chz) chz = pCenZ[k];
    }
    return { lx, ly, lz, hx, hy, hz, clx, cly, clz, chx, chy, chz };
  }
  function buildPair(s, e, b) {
    let bestCost = Infinity, bestAx = -1, bestBin = 0;
    const cMin = [b.clx, b.cly, b.clz], cMax = [b.chx, b.chy, b.chz], pCen = [pCenX, pCenY, pCenZ];
    for (let ax = 0; ax < 3; ax++) {
      const ext = cMax[ax] - cMin[ax];
      if (ext < 1e-6) continue;
      bLoX.fill(Infinity); bLoY.fill(Infinity); bLoZ.fill(Infinity);
      bHiX.fill(-Infinity); bHiY.fill(-Infinity); bHiZ.fill(-Infinity);
      bCnt.fill(0);
      const sc = BINS / ext, loA = cMin[ax], cenA = pCen[ax];
      for (let i = s; i < e; i++) {
        const k = idx[i];
        const bi = Math.min(BINS - 1, Math.max(0, Math.floor((cenA[k] - loA) * sc)));
        bCnt[bi]++;
        if (pLoX[k] < bLoX[bi]) bLoX[bi] = pLoX[k]; if (pLoY[k] < bLoY[bi]) bLoY[bi] = pLoY[k]; if (pLoZ[k] < bLoZ[bi]) bLoZ[bi] = pLoZ[k];
        if (pHiX[k] > bHiX[bi]) bHiX[bi] = pHiX[k]; if (pHiY[k] > bHiY[bi]) bHiY[bi] = pHiY[k]; if (pHiZ[k] > bHiZ[bi]) bHiZ[bi] = pHiZ[k];
      }
      let lx = Infinity, ly = Infinity, lz = Infinity, hx = -Infinity, hy = -Infinity, hz = -Infinity, c = 0;
      for (let bi = BINS - 1; bi > 0; bi--) {
        c += bCnt[bi];
        if (bCnt[bi] > 0) {
          if (bLoX[bi] < lx) lx = bLoX[bi]; if (bLoY[bi] < ly) ly = bLoY[bi]; if (bLoZ[bi] < lz) lz = bLoZ[bi];
          if (bHiX[bi] > hx) hx = bHiX[bi]; if (bHiY[bi] > hy) hy = bHiY[bi]; if (bHiZ[bi] > hz) hz = bHiZ[bi];
        }
        rCnt[bi] = c;
        rArea[bi] = c ? ((hx - lx) * (hy - ly) + (hy - ly) * (hz - lz) + (hz - lz) * (hx - lx)) : 0;
      }
      lx = Infinity; ly = Infinity; lz = Infinity; hx = -Infinity; hy = -Infinity; hz = -Infinity; c = 0;
      for (let bi = 0; bi < BINS - 1; bi++) {
        c += bCnt[bi];
        if (bCnt[bi] > 0) {
          if (bLoX[bi] < lx) lx = bLoX[bi]; if (bLoY[bi] < ly) ly = bLoY[bi]; if (bLoZ[bi] < lz) lz = bLoZ[bi];
          if (bHiX[bi] > hx) hx = bHiX[bi]; if (bHiY[bi] > hy) hy = bHiY[bi]; if (bHiZ[bi] > hz) hz = bHiZ[bi];
        }
        if (!c || !rCnt[bi + 1]) continue;
        const cost = ((hx - lx) * (hy - ly) + (hy - ly) * (hz - lz) + (hz - lz) * (hx - lx)) * c + rArea[bi + 1] * rCnt[bi + 1];
        if (cost < bestCost) { bestCost = cost; bestAx = ax; bestBin = bi + 1; }
      }
    }
    let mid = (s + e) >> 1;
    if (bestAx >= 0) {
      const ext = cMax[bestAx] - cMin[bestAx], sc = BINS / ext, loA = cMin[bestAx], cenA = pCen[bestAx];
      let i = s, j = e;
      while (true) {
        while (i < j && Math.min(BINS - 1, Math.floor((cenA[idx[i]] - loA) * sc)) < bestBin) i++;
        while (i < j && !(Math.min(BINS - 1, Math.floor((cenA[idx[j - 1]] - loA) * sc)) < bestBin)) j--;
        if (i >= j) break;
        const tmp = idx[i]; idx[i] = idx[j - 1]; idx[j - 1] = tmp;
        i++; j--;
      }
      if (i > s && i < e) mid = i;
    }
    const pairSlot = nodeLen;
    nodeLen += 2;
    const bL = computeBounds(s, mid), bR = computeBounds(mid, e);
    packNode(pairSlot, bL.lx, bL.ly, bL.lz, bL.hx, bL.hy, bL.hz, (mid - s === 1) ? (0x80000000 | idx[s]) : buildPair(s, mid, bL));
    packNode(pairSlot + 1, bR.lx, bR.ly, bR.lz, bR.hx, bR.hy, bR.hz, (e - mid === 1) ? (0x80000000 | idx[mid]) : buildPair(mid, e, bR));
    return pairSlot;
  }
  if (N === 1) {
    nodeLen = 1;
    packNode(0, pLoX[0], pLoY[0], pLoZ[0], pHiX[0], pHiY[0], pHiZ[0], 0x80000000);
  } else {
    buildPair(0, N, computeBounds(0, N));
  }
  return {
    nodes: nodes.subarray(0, nodeLen * 4),
    nodeCount: nodeLen,
    activeBricks: N,
    rootMin: [rLoX, rLoY, rLoZ],
    rootSpan: [rSpanX, rSpanY, rSpanZ],
    bvhBuildMs: performance.now() - t0,
  };
}

/**
 * Heuristic grounded in Apple M1 Metal-3 benchmarks (benchmark/bench_tight_bricks.py):
 * Returns true when an EG 2023 'blue' 4^3 Brick-BVH outperforms dense FP16 3D texture sphere tracing
 * (large / high-res SDF volumes that spill GPU L2 cache or exceed ~12x the SDF clip distance).
 */
export function shouldUseBrickBVH(sdfDims, sdfSpan, clip = 1.5) {
  const bytes = sdfDims[0] * sdfDims[1] * sdfDims[2] * 2;
  const maxSpan = Math.max(sdfSpan[0], sdfSpan[1], sdfSpan[2]);
  return bytes > 2.5 * 1024 * 1024 || (clip > 0 && maxSpan / clip >= 12);
}

// Reusable WGSL traversal snippet for pure-SDF far-field tracing against a Dual-Child Quantized
// SAH Brick-BVH2 (`brickNodes: array<vec4<u32>>`, built by buildTightBrickBVH or buildBrickBVHFromMap).
export const BRICK_BVH_WGSL = /* wgsl */`
fn brickBoxHit(nd: vec4<u32>, qInv: vec3<f32>, qOff: vec3<f32>, tMin: f32, tMax: f32) -> vec2<f32> {
  let lo = vec3<f32>(f32(nd.x & 0xFFFFu), f32(nd.x >> 16u), f32(nd.y & 0xFFFFu));
  let hi = vec3<f32>(f32(nd.y >> 16u), f32(nd.z & 0xFFFFu), f32(nd.z >> 16u));
  let a = lo * qInv + qOff;
  let b = hi * qInv + qOff;
  let nT = min(a, b);
  let fT = max(a, b);
  return vec2<f32>(max(tMin, max(nT.x, max(nT.y, nT.z))), min(tMax, min(fT.x, min(fT.y, fT.z))));
}
`;
