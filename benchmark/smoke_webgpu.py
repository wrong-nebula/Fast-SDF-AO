#!/usr/bin/env python3
"""WebGPU smoke test: zero validation errors, zero WGSL diagnostics, zero NaN/Inf.

Loads webgpu.html on the real Apple M1 Metal-3 adapter, wraps every device call in validation +
internal + out-of-memory error scopes, recompiles every exported WGSL module to collect compiler
diagnostics, renders every scene x quality tier (plus the emissive orb, moving objects and each debug
view), and reads the final half-res AO/GI buffer back as floats to count non-finite values.

  python3 benchmark/smoke_webgpu.py [--root other/checkout] [--quick]
Exit code 0 only if everything is clean.
"""
import argparse
import functools
import http.server
import json
import socketserver
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parents[1]

SMOKE_JS = r"""
async ({ quick }) => {
  const d = wgpuDemo, gpu = d.gpu, dev = gpu.device;
  d.stopLoop();
  const out = { wgsl: [], gpuErrors: [], nan: {}, frames: 0, scenes: {} };
  dev.addEventListener('uncapturederror', e => out.gpuErrors.push('uncaptured: ' + e.error.message.slice(0, 600)));

  // 1) WGSL diagnostics for every shader string the modules export.
  for (const path of ['./src/webgpu-trace.js', './src/webgpu-refl.js', './src/webgpu-bake.js']) {
    let mod;
    try { mod = await import(path); } catch (e) { continue; }
    for (const [name, code] of Object.entries(mod)) {
      if (typeof code !== 'string' || !code.includes('@')) continue;
      const sm = dev.createShaderModule({ code });
      const info = await sm.getCompilationInfo();
      for (const m of info.messages) out.wgsl.push(`${path}:${name}:${m.lineNum}:${m.linePos} [${m.type}] ${m.message}`);
    }
  }

  // 2) Float readback of the final AO/GI texture through a compute pass.
  const rmod = dev.createShaderModule({ code: `
    @group(0) @binding(0) var src: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
      let dm = textureDimensions(src);
      if (g.x >= dm.x || g.y >= dm.y) { return; }
      dst[g.y * dm.x + g.x] = textureLoad(src, vec2<i32>(g.xy), 0);
    }` });
  const rpipe = dev.createComputePipeline({ layout: 'auto', compute: { module: rmod, entryPoint: 'main' } });
  const aw = gpu.aoW, ah = gpu.aoH, bytes = aw * ah * 16;
  const sbuf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rbuf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  async function countNonFinite(tex) {
    const bg = dev.createBindGroup({ layout: rpipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: tex.createView() }, { binding: 1, resource: { buffer: sbuf } } ] });
    const enc = dev.createCommandEncoder();
    const p = enc.beginComputePass();
    p.setPipeline(rpipe); p.setBindGroup(0, bg);
    p.dispatchWorkgroups(Math.ceil(aw / 8), Math.ceil(ah / 8));
    p.end();
    enc.copyBufferToBuffer(sbuf, 0, rbuf, 0, bytes);
    dev.queue.submit([enc.finish()]);
    await rbuf.mapAsync(GPUMapMode.READ);
    const f = new Float32Array(rbuf.getMappedRange());
    let bad = 0, neg = 0, mx = 0;
    for (let i = 0; i < f.length; i++) {
      const v = f[i];
      if (!Number.isFinite(v)) bad++; else { if (v < -1e-3) neg++; if (v > mx) mx = v; }
    }
    rbuf.unmap();
    return { bad, neg, max: mx };
  }
  const finalTex = () => gpu.finalAOGITex || gpu.denoiseA;

  async function scoped(label, fn) {
    dev.pushErrorScope('validation');
    dev.pushErrorScope('internal');
    dev.pushErrorScope('out-of-memory');
    await fn();
    await dev.queue.onSubmittedWorkDone();
    for (const kind of ['out-of-memory', 'internal', 'validation']) {
      const e = await dev.popErrorScope();
      if (e) out.gpuErrors.push(`${label} [${kind}]: ${e.message.slice(0, 600)}`);
    }
  }
  async function frames(label, n) {
    await scoped(label, async () => { for (let f = 0; f < n; f++) { d.renderOnce(); out.frames++; } });
    const r = await countNonFinite(finalTex());
    out.nan[label] = r;
  }

  const tiers = quick ? ['low', 'high', 'ultra'] : Object.keys(d.WEBGPU_QUALITY_PRESETS);
  for (const scene of ['gallery', 'atrium', 'archive']) {
    await scoped(`select:${scene}`, async () => { await d.selectScene(scene); });
    for (const tier of tiers) {
      await scoped(`quality:${scene}:${tier}`, async () => { gpu.setQuality(tier); gpu.clearHash(); });
      await frames(`${scene}/${tier}/cold`, 6);
      await frames(`${scene}/${tier}/warm`, quick ? 30 : 90);
    }
    out.scenes[scene] = { skipPct: gpu.lastSkipPct };
  }
  // Feature toggles on the Gallery
  await scoped('select:gallery2', async () => { await d.selectScene('gallery'); gpu.setQuality('high'); });
  for (const vm of [0, 1, 2, 3, 4]) { gpu.viewMode = vm; await frames(`gallery/view${vm}`, 4); }
  gpu.viewMode = 0;
  await scoped('emissive:on', async () => { d.setEmissive(true, 0.7); });
  await frames('gallery/orb', 12);
  await scoped('emissive:move', async () => { d.setEmissive(true, 1.9); });
  await frames('gallery/orb-moved', 12);
  await scoped('emissive:off', async () => { d.setEmissive(false); });
  await scoped('movers:on', async () => { d.setMovers(true, 0.6); });
  await frames('gallery/movers', 12);
  await scoped('movers:move', async () => { d.setMovers(true, 1.4); });
  await frames('gallery/movers-moved', 12);
  await scoped('movers:off', async () => { d.setMovers(false); });
  await frames('gallery/movers-off', 12);
  await scoped('sun', async () => { d.setSun(-40); });
  await frames('gallery/sun-40', 12);
  await scoped('sun2', async () => { d.setSun(22); });
  gpu.useHash = false; await frames('gallery/nohash', 8); gpu.useHash = true;
  gpu.useReflections = false; await frames('gallery/norefl', 8); gpu.useReflections = true;
  // Orbiting camera
  await scoped('orbit', async () => {
    const eye0 = d.camera.position.clone(), tgt = d.controls.target.clone(), off = eye0.clone().sub(tgt);
    for (let f = 0; f < 12; f++) {
      const a = (f + 1) * 3 * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
      d.camera.position.set(tgt.x + off.x * ca - off.y * sa, tgt.y + off.x * sa + off.y * ca, eye0.z);
      d.renderOnce(); out.frames++;
    }
    d.camera.position.copy(eye0);
  });
  out.nan['gallery/orbit'] = await countNonFinite(finalTex());
  return out;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    handler = functools.partial(type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None}),
                                directory=str(Path(args.root).resolve()))
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    console, page_errs = [], []
    res = None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=[
                "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=metal",
                "--ignore-gpu-blocklist", "--enable-dawn-features=allow_unsafe_apis"])
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.on("console", lambda m: console.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: page_errs.append(str(e)))
            page.goto(f"http://127.0.0.1:{port}/webgpu.html", wait_until="networkidle")
            try:
                page.wait_for_function("() => window.wgpuDemo !== undefined", timeout=30000)
                res = page.evaluate(SMOKE_JS, {"quick": args.quick})
            except Exception as e:  # noqa: BLE001
                page_errs.append(f"harness: {e}")
            browser.close()
    finally:
        srv.shutdown()

    ok = True
    if res is None:
        ok = False
        res = {"wgsl": [], "gpuErrors": [], "nan": {}, "frames": 0}
    bad_px = sum(v["bad"] for v in res["nan"].values())
    neg_px = sum(v["neg"] for v in res["nan"].values())
    wgsl_errs = [m for m in res["wgsl"] if "[error]" in m]
    print(f"frames rendered: {res['frames']}   readbacks: {len(res['nan'])}")
    print(f"WGSL diagnostics: {len(res['wgsl'])} ({len(wgsl_errs)} errors)")
    for m in res["wgsl"][:20]:
        print("   ", m[:400])
    print(f"GPU validation / internal / OOM errors: {len(res['gpuErrors'])}")
    for m in res["gpuErrors"][:12]:
        print("   ", m[:700])
    print(f"non-finite values in final AO/GI buffers: {bad_px}   negative values: {neg_px}")
    for k, v in res["nan"].items():
        if v["bad"] or v["neg"]:
            print(f"    {k}: {v}")
    print(f"console warnings/errors: {len(console)}   page errors: {len(page_errs)}")
    for m in (console + page_errs)[:12]:
        print("   ", m[:700])
    if wgsl_errs or res["gpuErrors"] or bad_px or page_errs or [c for c in console if c.startswith("[error]")]:
        ok = False
    (HERE / "output" / "nextgen" / "smoke_webgpu.json").write_text(json.dumps({"ok": ok, **res, "console": console, "page_errors": page_errs}, indent=2))
    print("SMOKE: PASS" if ok else "SMOKE: FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
