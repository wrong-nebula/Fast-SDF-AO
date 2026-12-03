#!/usr/bin/env python3
"""Bias / variance decomposition of the WebGPU 1-bounce diffuse GI estimator (Gallery, Apple M1).

bench_gi_compare.py reports ONE number per tier (error against one 512-ray reference). This script
splits that number into its three physically different parts so that a floor can be proven instead
of assumed:

    E[(pred - ref512)^2]  =  bias^2  +  Var[pred]  +  Var[ref512]
                              |         |             `-- Monte Carlo noise of the 512-ray reference
                              |         `---------------- estimator noise (changes with the seed)
                              `-------------------------- systematic error (does not average out)

How each part is measured (no modelling, everything is observed):
  * ref_hq   : K x 512 stratified rays per pixel (default K = 16 -> 8,192 rays) traced with
               tools/trace_gi_decomp.cpp, which reproduces tools/trace_gi.cpp bit-for-bit at seed 0.
  * Var[ref] : per-pixel sample variance of the K independent 512-ray references.
  * Var[pred]: per-pixel sample variance over S renderer seeds. The renderer is quasi-random with a
               fixed per-pixel Cranley-Patterson rotation, so a "seed" is an integer shift of the
               pixel coordinate fed to the rotation (gpu.seedShift); nothing else changes.
  * bias     : mean over seeds minus ref_hq (corrected for the Var[pred]/S + Var[ref]/K it contains).

The predicted buffer is the renderer's own final half-res linear GI texture (float readback through a
compute pass), sampled on the 320 x 180 lattice of half-res texels (2i+1, 2j+1), which are the texels
that cover the full-res pixels (4i+2, 4j+2) scored by bench_gi_compare.py.

  python3 benchmark/gi_decomp.py --tag main
  python3 benchmark/gi_decomp.py --root /path/to/other/checkout --tag baseline --tiers high,ultra
"""
import argparse
import base64
import functools
import http.server
import json
import math
import socketserver
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parents[1]
W, H = 1280, 720
AW, AH = 640, 360
LW, LH = 320, 180
VIEWS = {
    "front": ([0.0, -5.95, 2.15], [0.0, 0.75, 1.55]),
    "panned": ([-0.9, -4.60, 2.05], [1.9, 1.25, 1.45]),
}
SUN_DEG = 22


def lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)


def aces(x):
    x = np.maximum(x, 0.0)
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def tone(x):
    """Same display transform bench_gi_compare.py scores PSNR in."""
    return lin_to_srgb(aces(np.maximum(x, 0.0) * 1.15))


def psnr_from_mse(mse):
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def bleed_pct(pred, ref):
    red = (ref[:, 0] - ref[:, 2]) > 0.06
    if not np.any(red):
        return 100.0
    return float(100.0 * np.mean(pred[red, 0] - pred[red, 2]) / max(np.mean(ref[red, 0] - ref[red, 2]), 1e-5))


INJECT_JS = r"""
() => {
  const d = wgpuDemo, gpu = d.gpu, dev = gpu.device;
  d.stopLoop();
  const main = document.querySelector('main');
  main.style.padding = '0'; main.style.maxWidth = 'none';
  for (const el of main.children) if (el.id !== 'view') el.style.display = 'none';
  document.querySelector('#hud').style.display = 'none';
  const c = document.querySelector('#c');
  c.style.width = '1280px'; c.style.height = '720px';

  const mod = dev.createShaderModule({ code: `
    @group(0) @binding(0) var src: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
    @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
      let dm = textureDimensions(src);
      if (g.x >= dm.x || g.y >= dm.y) { return; }
      dst[g.y * dm.x + g.x] = textureLoad(src, vec2<i32>(g.xy), 0);
    }` });
  const pipe = dev.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
  const aw = gpu.aoW, ah = gpu.aoH, bytes = aw * ah * 16;
  const sbuf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rbuf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  // Full float readback of any half-res texture that has TEXTURE_BINDING (no COPY_SRC needed).
  async function readHalf(tex) {
    const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: tex.createView() }, { binding: 1, resource: { buffer: sbuf } } ] });
    const enc = dev.createCommandEncoder();
    const p = enc.beginComputePass();
    p.setPipeline(pipe); p.setBindGroup(0, bg);
    p.dispatchWorkgroups(Math.ceil(aw / 8), Math.ceil(ah / 8));
    p.end();
    enc.copyBufferToBuffer(sbuf, 0, rbuf, 0, bytes);
    dev.queue.submit([enc.finish()]);
    await rbuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rbuf.getMappedRange().slice(0));
    rbuf.unmap();
    return out;
  }
  // (2i+1, 2j+1) lattice -> 320 x 180 x nch, base64 float32.
  function lattice(full, nch) {
    const lw = aw >> 1, lh = ah >> 1, out = new Float32Array(lw * lh * nch);
    let k = 0;
    for (let j = 0; j < lh; j++) for (let i = 0; i < lw; i++) {
      const o = ((2 * j + 1) * aw + (2 * i + 1)) * 4;
      for (let ch = 0; ch < nch; ch++) out[k++] = full[o + ch];
    }
    const u8 = new Uint8Array(out.buffer);
    let s = '';
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }
  // The texture the composite pass samples for the frame that was just rendered.
  function finalTex() {
    if (gpu.finalAOGITex) return gpu.finalAOGITex;            // current renderer exposes it
    const q = d.WEBGPU_QUALITY_PRESETS[gpu.quality];           // baseline: replicate render() selection
    const eff = gpu.__lastCamSame ? q.denoisePasses : Math.min(q.denoisePasses, 2);
    if (!gpu.useGI) return gpu.denoiseA;
    return eff === 2 ? gpu.denoiseB : gpu.denoiseA;
  }
  // Baseline bookkeeping: remember whether the camera was static for the frame just rendered.
  if (!('finalAOGITex' in gpu)) {
    const origRender = gpu.render.bind(gpu);
    gpu.render = (...a) => { gpu.__lastCamSame = gpu.hasPrev; return origRender(...a); };
  }
  window.__decomp = {
    setup: async ({ eye, target, tier, sun }) => {
      await d.selectScene('gallery');
      gpu.setQuality(tier);
      gpu.useReflections = false;
      gpu.viewMode = 2;
      d.setEmissive(false);
      d.WEBGPU_QUALITY_PRESETS[tier].multiBounce = false;
      gpu.sunDir = sun;
      gpu.relight(false);
      d.camera.position.set(...eye);
      d.controls.target.set(...target);
      d.controls.update();
    },
    gbuffer: async () => {
      gpu.seedShift = [0, 0];
      gpu.clearHash();
      d.renderOnce();
      await dev.queue.onSubmittedWorkDone();
      const cur = 1 - gpu.pingIdx;
      const pos = await readHalf(gpu.gPosDepth[cur]);
      const nor = await readHalf(gpu.gNormal[cur]);
      return { pos: lattice(pos, 4), nor: lattice(nor, 4) };
    },
    run: async ({ seedShift, checkpoints, raw }) => {
      gpu.seedShift = seedShift;
      gpu.useHash = !raw;
      gpu.clearHash();
      const out = {};
      const last = Math.max(...checkpoints);
      let acc = null;
      for (let f = 1; f <= last; f++) {
        d.renderOnce();
        if (raw) {
          // Unfiltered per-frame estimate (no hash, no temporal, no denoise), averaged over frames here.
          await dev.queue.onSubmittedWorkDone();
          const cur = await readHalf(gpu.rawAOGI);
          if (!acc) acc = new Float64Array(cur.length);
          for (let i = 0; i < cur.length; i++) acc[i] += cur[i];
          if (checkpoints.includes(f)) {
            const m = new Float32Array(acc.length);
            for (let i = 0; i < acc.length; i++) m[i] = acc[i] / f;
            out[f] = lattice(m, 4);
          }
        } else if (checkpoints.includes(f)) {
          await dev.queue.onSubmittedWorkDone();
          out[f] = lattice(await readHalf(finalTex()), 4);
        }
      }
      gpu.useHash = true;
      return out;
    },
  };
  return { aoW: aw, aoH: ah, hasSeed: true };
}
"""


def b64f32(s, shape):
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).reshape(shape).copy()


def sun_dir(deg):
    a = math.radians(deg)
    return [math.sin(a) * 0.86, -0.34, math.cos(a) * 0.86 + 0.18]


def trace_reference(tracer, tris, samples_path, out_dir, sun, k_seeds):
    refs = []
    for s in range(k_seeds):
        outp = out_dir / f"ref_seed{s}.f32"
        if not outp.exists():
            subprocess.check_call([str(tracer), str(tris), str(samples_path), str(outp),
                                   str(sun[0]), str(sun[1]), str(sun[2]), str(s), "16", "32", "6"],
                                  stdout=subprocess.DEVNULL)
        refs.append(np.fromfile(outp, dtype=np.float32).reshape(-1, 8))
    return np.stack(refs)  # (K, N, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE), help="checkout to serve (default: this repo)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tiers", default="very_low,low,medium,high,very_high,ultra")
    ap.add_argument("--frames", default="1,2,4,8,16,32,64")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--ref-seeds", type=int, default=16)
    ap.add_argument("--views", default="front,panned")
    ap.add_argument("--raw", action="store_true",
                    help="score the unfiltered per-frame estimate averaged over frames (hash/temporal/denoise bypassed): isolates estimator bias")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = HERE / "output" / "nextgen" / "gi_decomp" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tracer = HERE / "output" / "nextgen" / "bin" / "trace_gi_decomp"
    if not tracer.exists():
        cmd = ["c++", "-O3", "-std=c++17", "-pthread"]
        try:
            sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
            inc = Path(sdk) / "usr/include/c++/v1"
            if inc.exists():
                cmd += ["-isystem", str(inc)]
        except Exception:
            pass
        tracer.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(cmd + [str(HERE / "tools" / "trace_gi_decomp.cpp"), "-o", str(tracer)])
    tris = out_dir / "gallery_gi_tris.f32"
    if not tris.exists():
        subprocess.check_call(["node", "tools/gen_gallery.mjs", "--tris-only", "--export-gi-tris", str(tris)],
                              cwd=str(HERE), stdout=subprocess.DEVNULL)

    tiers = [t for t in args.tiers.split(",") if t]
    checkpoints = sorted(int(f) for f in args.frames.split(","))
    views = [v for v in args.views.split(",") if v]

    handler = functools.partial(type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None}),
                                directory=str(root))
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    console_errs, page_errs = [], []
    results = {"tag": args.tag, "root": str(root), "seeds": args.seeds, "ref_rays": 512 * args.ref_seeds,
               "checkpoints": checkpoints, "views": {}}
    t_start = time.perf_counter()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=[
                "--enable-unsafe-webgpu", "--use-angle=metal", "--ignore-gpu-blocklist",
                "--enable-dawn-features=allow_unsafe_apis"])
            page = browser.new_page(viewport={"width": W, "height": H})
            page.on("console", lambda m: console_errs.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errs.append(str(e)))
            page.goto(f"http://127.0.0.1:{port}/webgpu.html", wait_until="networkidle")
            page.wait_for_function("() => window.wgpuDemo !== undefined", timeout=30000)
            info = page.evaluate(INJECT_JS)
            assert (info["aoW"], info["aoH"]) == (AW, AH), info
            available = page.evaluate("() => Object.keys(wgpuDemo.WEBGPU_QUALITY_PRESETS)")
            tiers = [t for t in tiers if t in available]
            sun = sun_dir(SUN_DEG)
            sun = page.evaluate("""async (deg) => { wgpuDemo.setSun(deg); return wgpuDemo.gpu.sunDir; }""", SUN_DEG)

            for vname in views:
                eye, tgt = VIEWS[vname]
                vdir = out_dir / vname
                vdir.mkdir(exist_ok=True)
                page.evaluate("(a) => __decomp.setup(a)", {"eye": eye, "target": tgt, "tier": tiers[0], "sun": sun})
                gb = page.evaluate("() => __decomp.gbuffer()")
                pos = b64f32(gb["pos"], (LH * LW, 4))
                nor = b64f32(gb["nor"], (LH * LW, 4))
                valid = (pos[:, 3] > 0.0) & (nor[:, 3] > 0.5)
                samples = np.concatenate([pos[:, :3], np.where(valid[:, None], nor[:, :3], 0.0)], axis=1).astype(np.float32)
                sp = vdir / "samples.f32"
                # Reference cache is keyed by the exact sample points.
                if not sp.exists() or not np.array_equal(np.fromfile(sp, dtype=np.float32).reshape(-1, 6), samples):
                    for old in vdir.glob("ref_seed*.f32"):
                        old.unlink()
                    samples.tofile(sp)
                refs_all = trace_reference(tracer, tris, sp, vdir, sun, args.ref_seeds)
                ao_hq = refs_all[:, valid, 0].astype(np.float64).mean(axis=0)
                refs = refs_all[:, valid, 1:4].astype(np.float64)
                ref512 = refs[0]                       # the benchmark's reference realisation (seed 0)
                ref_hq = refs.mean(axis=0)             # K x 512 rays
                var_ref512 = refs.var(axis=0, ddof=1)  # per-pixel variance of ONE 512-ray reference
                t_ref512, t_hq = tone(ref512), tone(ref_hq)
                t_refs = tone(refs)
                var_ref_tone = t_refs.var(axis=0, ddof=1)
                # Floor: what a noise-free, bias-free estimator scores against ONE 512-ray reference.
                # Seed 0 is excluded from the mean it is compared with so the two are independent.
                hq_wo0 = refs[1:].mean(axis=0)
                floor = {
                    "lin_mae": float(np.abs(hq_wo0 - ref512).mean()),
                    "lin_rmse": float(np.sqrt(((hq_wo0 - ref512) ** 2).mean())),
                    "srgb_psnr": psnr_from_mse(float(((tone(hq_wo0) - t_ref512) ** 2).mean())),
                    "red_bleed_pct": bleed_pct(hq_wo0, ref512),
                    "ref512_sigma_lin": float(np.sqrt(var_ref512.mean())),
                    "ref512_sigma_tone": float(np.sqrt(var_ref_tone.mean())),
                    "mean_gi": float(ref_hq.mean()),
                    "valid_px": int(valid.sum()),
                }
                results["views"][vname] = {"floor": floor, "tiers": {}}
                print(f"[{vname}] ref floor (perfect estimator vs one 512-ray ref): MAE {floor['lin_mae']:.5f}  "
                      f"PSNR {floor['srgb_psnr']:.2f} dB  sigma_ref {floor['ref512_sigma_lin']:.5f}  ({floor['valid_px']} px)")

                for tier in tiers:
                    page.evaluate("(a) => __decomp.setup(a)", {"eye": eye, "target": tgt, "tier": tier, "sun": sun})
                    stack = {f: [] for f in checkpoints}
                    stack_ao = {f: [] for f in checkpoints}
                    for s in range(args.seeds):
                        shift = [0, 0] if s == 0 else [(37 * s) % 251, (91 * s) % 241]
                        res = page.evaluate("(a) => __decomp.run(a)", {"seedShift": shift, "checkpoints": checkpoints, "raw": args.raw})
                        for f in checkpoints:
                            arr = b64f32(res[str(f)], (LH * LW, 4))[valid].astype(np.float64)
                            stack[f].append(arr[:, :3])
                            stack_ao[f].append(arr[:, 3])
                    rows = {}
                    for f in checkpoints:
                        g = np.stack(stack[f])                  # (S, N, 3)
                        nan = int(np.count_nonzero(~np.isfinite(g)))
                        g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                        S = g.shape[0]
                        mean_g = g.mean(axis=0)
                        var_g = g.var(axis=0, ddof=1) if S > 1 else np.zeros_like(mean_g)
                        # Linear domain decomposition against ref_hq.
                        raw_b2 = ((mean_g - ref_hq) ** 2).mean()
                        b2 = max(0.0, raw_b2 - var_g.mean() / S - var_ref512.mean() / args.ref_seeds)
                        # Display (tone-mapped sRGB) domain decomposition: this is the PSNR domain.
                        tg = tone(g)
                        mean_t = tg.mean(axis=0)
                        var_t = tg.var(axis=0, ddof=1) if S > 1 else np.zeros_like(mean_t)
                        raw_b2_t = ((mean_t - t_hq) ** 2).mean()
                        b2_t = max(0.0, raw_b2_t - var_t.mean() / S - var_ref_tone.mean() / args.ref_seeds)
                        mse512_t = float(((tg - t_ref512[None]) ** 2).mean())   # what the benchmark sees (avg over seeds)
                        rows[f] = {
                            "nan": nan,
                            "lin_mae_vs_ref512": float(np.abs(g - ref512[None]).mean()),
                            "lin_mae_vs_hq": float(np.abs(g - ref_hq[None]).mean()),
                            "lin_bias_signed": float((mean_g - ref_hq).mean()),
                            "lin_bias2": float(b2),
                            "lin_var": float(var_g.mean()),
                            "lin_var_ref512": float(var_ref512.mean()),
                            "srgb_psnr_vs_ref512": psnr_from_mse(mse512_t),
                            "srgb_psnr_seed0_vs_ref512": psnr_from_mse(float(((tg[0] - t_ref512) ** 2).mean())),
                            "srgb_psnr_vs_hq": psnr_from_mse(float(((tg - t_hq[None]) ** 2).mean())),
                            "tone_bias2": float(b2_t),
                            "tone_var": float(var_t.mean()),
                            "tone_var_ref512": float(var_ref_tone.mean()),
                            "tone_mse_vs_ref512": mse512_t,
                            "red_bleed_pct": bleed_pct(mean_g, ref_hq),
                        }
                        ao = np.nan_to_num(np.stack(stack_ao[f]), nan=0.0)
                        rows[f]["ao_mae_vs_hq"] = float(np.abs(ao - ao_hq[None]).mean())
                        rows[f]["ao_bias_signed"] = float((ao.mean(axis=0) - ao_hq).mean())
                        rows[f]["ao_var"] = float(ao.var(axis=0, ddof=1).mean()) if ao.shape[0] > 1 else 0.0
                    results["views"][vname]["tiers"][tier] = rows
                    r = rows[checkpoints[-1]]
                    tot = r["tone_bias2"] + r["tone_var"] + r["tone_var_ref512"]
                    print(f"[{vname}] {tier:9s} @{checkpoints[-1]:>3}f  PSNR {r['srgb_psnr_vs_ref512']:.2f} dB  MAE {r['lin_mae_vs_ref512']:.5f}"
                          f"  | tone MSE split: bias^2 {100 * r['tone_bias2'] / tot:5.1f}%  var {100 * r['tone_var'] / tot:5.1f}%"
                          f"  ref-noise {100 * r['tone_var_ref512'] / tot:5.1f}%  | bleed {r['red_bleed_pct']:.1f}%  | AO MAE {r['ao_mae_vs_hq']:.5f} (bias {r['ao_bias_signed']:+.5f})  nan {r['nan']}")
            browser.close()
    finally:
        srv.shutdown()

    results["console_errors"] = console_errs
    results["page_errors"] = page_errs
    results["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    (out_dir / "decomp.json").write_text(json.dumps(results, indent=2))

    print(f"\n=== GI error decomposition [{args.tag}] ({results['elapsed_s']} s, {args.seeds} seeds, ref {results['ref_rays']} rays) ===")
    for vname, v in results["views"].items():
        fl = v["floor"]
        print(f"\n{vname}: floor vs one 512-ray ref -> MAE {fl['lin_mae']:.5f}, PSNR {fl['srgb_psnr']:.2f} dB")
        print("| tier | frames | PSNR vs ref512 | MAE vs ref512 | MAE vs 8k-ray | bias^2 (tone) | var (tone) | ref noise (tone) | bleed % | signed lin bias | AO MAE vs 8k | AO bias |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tier, rows in v["tiers"].items():
            for f, r in rows.items():
                print(f"| {tier} | {f} | {r['srgb_psnr_vs_ref512']:.2f} | {r['lin_mae_vs_ref512']:.5f} | {r['lin_mae_vs_hq']:.5f} | "
                      f"{r['tone_bias2']:.2e} | {r['tone_var']:.2e} | {r['tone_var_ref512']:.2e} | {r['red_bleed_pct']:.1f} | "
                      f"{r['lin_bias_signed']:+.5f} | {r['ao_mae_vs_hq']:.5f} | {r['ao_bias_signed']:+.5f} |")
    print(f"\nconsole errors: {len(console_errs)}  page errors: {len(page_errs)}")
    for e in (console_errs + page_errs)[:8]:
        print("  ", e[:300])


if __name__ == "__main__":
    main()
