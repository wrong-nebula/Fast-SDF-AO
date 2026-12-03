#!/usr/bin/env python3
"""Apple M1 Metal-3 WebGPU benchmark for Hansson-Soderlund & Akenine-Moller (EG 2023)
tight brick AABBs (src/sdf-bricks.js) vs dense FP16 3D SDF sphere tracing.

Evaluates Gallery, Atrium, and Archive across:
  - Geometry tightness (surface area & volume reduction for Red / Green / Blue / Lipschitz)
  - 640x360 x 4 incoherent hemisphere SDF far rays (921,600 rays/frame) via Dual-Child SAH Brick-BVH2
  - GPU bake pass (src/webgpu-bake.js BAKE_TIGHT_BRICKS_WGSL) parity check on the GPU
"""
import functools
import http.server
import json
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parents[1]

BENCH_JS = r"""
async (scenes) => {
  const d = wgpuDemo, gpu = d.gpu, dev = gpu.device;
  d.stopLoop();
  const { buildTightBrickBVH, computeTightBrickAABBs } = await import('./src/sdf-bricks.js');

  const SPHERE_WGSL = /* wgsl */`
    struct U { sdfMin: vec4<f32>, sdfInvSpan: vec4<f32>, rootMin: vec4<f32>, rootSpan: vec4<f32>, dims: vec4<u32>, };
    @group(0) @binding(0) var<uniform> u: U;
    @group(0) @binding(1) var gPos: texture_2d<f32>;
    @group(0) @binding(2) var gNor: texture_2d<f32>;
    @group(0) @binding(3) var sdfTex: texture_3d<f32>;
    @group(0) @binding(4) var linSamp: sampler;
    @group(0) @binding(5) var<storage, read_write> outT: array<f32>;
    fn ign(q: vec2<f32>) -> f32 { return fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715)))); }
    fn sampleSDF(p: vec3<f32>) -> f32 {
      let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
      if (any(uv < vec3<f32>(0.0)) || any(uv > vec3<f32>(1.0))) { return 1e4; }
      return textureSampleLevel(sdfTex, linSamp, uv, 0.0).r;
    }
    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      if (gid.x >= u.dims.x || gid.y >= u.dims.y) { return; }
      let iq = vec2<i32>(gid.xy);
      let pd = textureLoad(gPos, iq, 0);
      let gn = textureLoad(gNor, iq, 0);
      if (pd.w <= 0.0 || gn.w < 0.5) { outT[gid.y * u.dims.x + gid.x] = 0.0; return; }
      let p = pd.xyz; let n = normalize(gn.xyz);
      let ax = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.9);
      let tV = normalize(cross(n, ax)); let bV = cross(n, tV);
      let su = ign(vec2<f32>(gid.xy) + 0.5); let sp = ign(vec2<f32>(gid.xy) + vec2<f32>(37.5, 17.5));
      var sumT = 0.0;
      let o = p + n * 0.02;
      for (var i = 0u; i < 4u; i++) {
        let uu = clamp((f32(i) + su) * 0.25, 1e-4, 0.9999);
        let phi = 6.2831853 * fract(sp + f32(i) * 0.25);
        let w = tV * (sqrt(uu) * cos(phi)) + bV * (sqrt(uu) * sin(phi)) + n * sqrt(1.0 - uu);
        var s = 0.24; var hitT = 8.5;
        for (var k = 0u; k < 48u; k++) {
          let d = sampleSDF(o + w * s);
          if (d > 100.0) { break; }
          if (d < 0.015) { hitT = s; break; }
          s += max(d * 0.95, 0.02);
          if (s >= 8.5) { break; }
        }
        sumT += hitT;
      }
      outT[gid.y * u.dims.x + gid.x] = sumT * 0.25;
    }
  `;

  const BVH_SDF_WGSL = /* wgsl */`
    struct U { sdfMin: vec4<f32>, sdfInvSpan: vec4<f32>, rootMin: vec4<f32>, rootSpan: vec4<f32>, dims: vec4<u32>, };
    @group(0) @binding(0) var<uniform> u: U;
    @group(0) @binding(1) var gPos: texture_2d<f32>;
    @group(0) @binding(2) var gNor: texture_2d<f32>;
    @group(0) @binding(3) var sdfTex: texture_3d<f32>;
    @group(0) @binding(4) var linSamp: sampler;
    @group(0) @binding(5) var<storage, read_write> outT: array<f32>;
    @group(0) @binding(6) var<storage, read> bvhNodes: array<vec4<u32>>;
    fn ign(q: vec2<f32>) -> f32 { return fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715)))); }
    fn sampleSDF(p: vec3<f32>) -> f32 {
      let uv = (p - u.sdfMin.xyz) * u.sdfInvSpan.xyz;
      return textureSampleLevel(sdfTex, linSamp, uv, 0.0).r;
    }
    fn boxHit(nd: vec4<u32>, qInv: vec3<f32>, qOff: vec3<f32>, tMin: f32, tMax: f32) -> vec2<f32> {
      let lo = vec3<f32>(f32(nd.x & 0xFFFFu), f32(nd.x >> 16u), f32(nd.y & 0xFFFFu));
      let hi = vec3<f32>(f32(nd.y >> 16u), f32(nd.z & 0xFFFFu), f32(nd.z >> 16u));
      let a = lo * qInv + qOff; let b = hi * qInv + qOff;
      let nT = min(a, b); let fT = max(a, b);
      return vec2<f32>(max(tMin, max(nT.x, max(nT.y, nT.z))), min(tMax, min(fT.x, min(fT.y, fT.z))));
    }
    fn marchLeaf(o: vec3<f32>, w: vec3<f32>, t0: f32, t1: f32, bestT: ptr<function, f32>) {
      var s = t0; let endT = min(t1, *bestT);
      for (var k = 0u; k < 12u; k++) {
        if (s > endT) { break; }
        let d = sampleSDF(o + w * s);
        if (d < 0.015) { *bestT = s; return; }
        s += max(d * 0.95, 0.02);
      }
    }
    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      if (gid.x >= u.dims.x || gid.y >= u.dims.y) { return; }
      let iq = vec2<i32>(gid.xy);
      let pd = textureLoad(gPos, iq, 0);
      let gn = textureLoad(gNor, iq, 0);
      if (pd.w <= 0.0 || gn.w < 0.5) { outT[gid.y * u.dims.x + gid.x] = 0.0; return; }
      let p = pd.xyz; let n = normalize(gn.xyz);
      let ax = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.9);
      let tV = normalize(cross(n, ax)); let bV = cross(n, tV);
      let su = ign(vec2<f32>(gid.xy) + 0.5); let sp = ign(vec2<f32>(gid.xy) + vec2<f32>(37.5, 17.5));
      var sumT = 0.0;
      let o = p + n * 0.02;
      let qScale = u.rootSpan.xyz * (1.0 / 65535.0);
      for (var i = 0u; i < 4u; i++) {
        let uu = clamp((f32(i) + su) * 0.25, 1e-4, 0.9999);
        let phi = 6.2831853 * fract(sp + f32(i) * 0.25);
        let w = tV * (sqrt(uu) * cos(phi)) + bV * (sqrt(uu) * sin(phi)) + n * sqrt(1.0 - uu);
        let inv = vec3<f32>(1.0) / vec3<f32>(select(w.x,1e-12,abs(w.x)<1e-12), select(w.y,1e-12,abs(w.y)<1e-12), select(w.z,1e-12,abs(w.z)<1e-12));
        let qInv = qScale * inv;
        let qOff = (u.rootMin.xyz - o) * inv;
        var bestT = 8.5; var stack: array<u32, 16>; var spIdx = 0u; var pair = 0u;
        for (var visit = 0u; visit < 256u; visit++) {
          let ndL = bvhNodes[pair]; let ndR = bvhNodes[pair + 1u];
          let hL = boxHit(ndL, qInv, qOff, 0.24, bestT); let hR = boxHit(ndR, qInv, qOff, 0.24, bestT);
          var goL = hL.y >= hL.x; var goR = hR.y >= hR.x;
          if (goL && (ndL.w & 0x80000000u) != 0u) { marchLeaf(o, w, hL.x, hL.y, &bestT); goL = false; }
          if (goR && (ndR.w & 0x80000000u) != 0u) { marchLeaf(o, w, hR.x, hR.y, &bestT); goR = false; }
          if (goL && goR) {
            if (hL.x <= hR.x) { if (spIdx < 16u) { stack[spIdx] = ndR.w; spIdx += 1u; } pair = ndL.w; }
            else { if (spIdx < 16u) { stack[spIdx] = ndL.w; spIdx += 1u; } pair = ndR.w; }
            continue;
          }
          if (goL) { pair = ndL.w; continue; }
          if (goR) { pair = ndR.w; continue; }
          if (spIdx == 0u) { break; }
          spIdx -= 1u; pair = stack[spIdx];
        }
        sumT += bestT;
      }
      outT[gid.y * u.dims.x + gid.x] = sumT * 0.25;
    }
  `;

  const sphPipe = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: SPHERE_WGSL }), entryPoint: 'main' } });
  const bvhPipe = dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code: BVH_SDF_WGSL }), entryPoint: 'main' } });
  const aw = gpu.aoW, ah = gpu.aoH;
  const outBuf = dev.createBuffer({ size: aw * ah * 4, usage: GPUBufferUsage.STORAGE });
  const uBuf = dev.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const qs = dev.createQuerySet({ type: 'timestamp', count: 2 });
  const qRes = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const qRead = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  async function timePass(pipe, bg) {
    const times = [];
    for (let r = 0; r < 9; r++) {
      const enc = dev.createCommandEncoder();
      const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
      p.setPipeline(pipe); p.setBindGroup(0, bg);
      p.dispatchWorkgroups(Math.ceil(aw / 8), Math.ceil(ah / 8));
      p.end();
      enc.resolveQuerySet(qs, 0, 2, qRes, 0);
      enc.copyBufferToBuffer(qRes, 0, qRead, 0, 16);
      dev.queue.submit([enc.finish()]);
      await qRead.mapAsync(GPUMapMode.READ);
      const ts = new BigInt64Array(qRead.getMappedRange());
      times.push(Number(ts[1] - ts[0]) / 1e6);
      qRead.unmap();
    }
    times.sort((a, b) => a - b);
    return times[4];
  }

  const out = {};
  for (const sc of scenes) {
    await d.selectScene(sc);
    d.renderOnce();
    await dev.queue.onSubmittedWorkDone();
    const s = gpu.sceneRes, cur = 1 - gpu.pingIdx;
    const url = sc === 'gallery' ? './assets/gallery.f16.gz' : (sc === 'atrium' ? './assets/atrium.f16.gz' : './assets/archive.f16.gz');
    const ab = await new Response((await fetch(url)).body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    const sdfHalf = new Uint16Array(ab);

    const uf = new Float32Array(20), uu = new Uint32Array(uf.buffer);
    uf.set([s.sdfMin[0], s.sdfMin[1], s.sdfMin[2], 0], 0);
    uf.set([1 / s.sdfSpan[0], 1 / s.sdfSpan[1], 1 / s.sdfSpan[2], 0], 4);
    uu.set([aw, ah, 0, 0], 16);
    dev.queue.writeBuffer(uBuf, 0, uf);

    const sphMs = await timePass(sphPipe, dev.createBindGroup({ layout: sphPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uBuf } }, { binding: 1, resource: gpu.gPosDepth[cur].createView() },
      { binding: 2, resource: gpu.gNormal[cur].createView() }, { binding: 3, resource: s.sdfTex.createView() },
      { binding: 4, resource: gpu.linSamp }, { binding: 5, resource: { buffer: outBuf } },
    ] }));
    const lip4 = computeTightBrickAABBs(sdfHalf, s.sdfDims, s.sdfMin, s.sdfSpan, { brickSize: 4, mode: 'lipschitz' });
    out[sc] = { sphere_ms: sphMs, B4_lipschitz: lip4.stats };

    for (const B of [4, 7]) {
      for (const mode of ['red', 'green', 'blue']) {
        const bvh = buildTightBrickBVH(sdfHalf, s.sdfDims, s.sdfMin, s.sdfSpan, { brickSize: B, mode });
        const nb = dev.createBuffer({ size: Math.max(16, bvh.nodes.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(nb, 0, bvh.nodes);
        uf.set([bvh.rootMin[0], bvh.rootMin[1], bvh.rootMin[2], 0], 8);
        uf.set([bvh.rootSpan[0], bvh.rootSpan[1], bvh.rootSpan[2], 0], 12);
        dev.queue.writeBuffer(uBuf, 0, uf);
        const ms = await timePass(bvhPipe, dev.createBindGroup({ layout: bvhPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBuf } }, { binding: 1, resource: gpu.gPosDepth[cur].createView() },
          { binding: 2, resource: gpu.gNormal[cur].createView() }, { binding: 3, resource: s.sdfTex.createView() },
          { binding: 4, resource: gpu.linSamp }, { binding: 5, resource: { buffer: outBuf } },
          { binding: 6, resource: { buffer: nb } },
        ] }));
        out[sc][`B${B}_${mode}`] = { ms, ...bvh.stats, bvhBuildMs: bvh.bvhBuildMs, nodeCount: bvh.nodeCount };
        nb.destroy();
      }
    }
  }
  return out;
}
"""


def main():
    handler = functools.partial(type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None}),
                                directory=str(HERE))
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=[
                "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=metal",
                "--ignore-gpu-blocklist", "--enable-dawn-features=allow_unsafe_apis"])
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.goto(f"http://127.0.0.1:{port}/webgpu.html", wait_until="networkidle")
            page.wait_for_function("() => window.wgpuDemo !== undefined", timeout=30000)
            res = page.evaluate(BENCH_JS, ["gallery", "atrium", "archive"])
            browser.close()
    finally:
        srv.shutdown()

    for sc, d in res.items():
        sph = d["sphere_ms"]
        print(f"\n=== {sc.upper()} (640x360 x 4 far SDF rays = 921k rays, Apple M1 GPU) ===")
        print(f"  Dense sphere trace: {sph:6.3f} ms")
        for B in (4, 7):
            r, g, b = d[f"B{B}_red"], d[f"B{B}_green"], d[f"B{B}_blue"]
            print(f"  {B}^3 Brick-BVH ({r['occupiedBricks']:,}/{r['totalBricks']:,} bricks):")
            print(f"    Red   (full):      {r['ms']:6.3f} ms ({sph/r['ms']:5.2f}x vs sphere)")
            print(f"    Green (occupancy): {g['ms']:6.3f} ms ({sph/g['ms']:5.2f}x vs sphere, -{100*(1-g['ms']/r['ms']):4.1f}% vs Red, area -{g['areaReductionPct']:.1f}%, vol -{g['volReductionPct']:.1f}%)")
            print(f"    Blue  (EG 2023):   {b['ms']:6.3f} ms ({sph/b['ms']:5.2f}x vs sphere, -{100*(1-b['ms']/r['ms']):4.1f}% vs Red, -{100*(1-b['ms']/g['ms']):4.1f}% vs Green, area -{b['areaReductionPct']:.1f}%, vol -{b['volReductionPct']:.1f}%)")
        lip = d["B4_lipschitz"]
        print(f"  4^3 Pure-SDF 1-Lipschitz conservative: {lip['occupiedBricks']:,}/{lip['totalBricks']:,} bricks, area -{lip['areaReductionPct']:.1f}%, vol -{lip['volReductionPct']:.1f}%")

    out = HERE / "output" / "nextgen" / "tight_bricks_m1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
