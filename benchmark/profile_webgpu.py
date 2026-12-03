#!/usr/bin/env python3
"""Per-stage GPU timestamp profile of the WebGPU backend on Apple M1 Metal-3 (1280 x 720).

Uses `timestamp-query` begin/end writes on every pass (gpu.profileStages = true puts each compute
stage in its own pass) and reports, per quality tier and scene:
  * cold frames 1..16 after clearHash()  (per-stage GPU ms, per frame and mean)
  * settled frames (after 96 more frames)
  * wall-clock ms/frame for the same 16 cold frames measured exactly like bench_gi_compare.py
    (16 x renderOnce() then onSubmittedWorkDone), with profiling OFF so the pipeline is unchanged.

  python3 benchmark/profile_webgpu.py --tag main [--root other/checkout] [--tiers high,ultra]
"""
import argparse
import functools
import http.server
import json
import socketserver
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parents[1]

PROFILE_JS = r"""
async ({ scene, tier, reps }) => {
  const d = wgpuDemo, gpu = d.gpu, dev = gpu.device;
  d.stopLoop();
  await d.selectScene(scene);
  gpu.setQuality(tier);
  gpu.viewMode = 0;
  const med = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
  const min = a => Math.min(...a);

  // 1) Wall clock, profiling off (identical pipeline to the benchmarks).
  gpu.profileStages = false;
  const wallCold = [], wallSettled = [], wallFrame1 = [];
  for (let r = 0; r < reps; r++) {
    gpu.clearHash();
    await dev.queue.onSubmittedWorkDone();
    let t0 = performance.now();
    d.renderOnce();
    await dev.queue.onSubmittedWorkDone();
    wallFrame1.push(performance.now() - t0);
    gpu.clearHash();
    await dev.queue.onSubmittedWorkDone();
    t0 = performance.now();
    for (let f = 0; f < 16; f++) d.renderOnce();
    await dev.queue.onSubmittedWorkDone();
    wallCold.push((performance.now() - t0) / 16);
  }
  for (let f = 0; f < 96; f++) d.renderOnce();
  await dev.queue.onSubmittedWorkDone();
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    for (let f = 0; f < 24; f++) d.renderOnce();
    await dev.queue.onSubmittedWorkDone();
    wallSettled.push((performance.now() - t0) / 24);
  }
  const settledSkip = gpu.lastSkipPct;

  // 2) Per-stage GPU timestamps.
  const out = { wallColdMin: min(wallCold), wallColdMed: med(wallCold), wallFrame1Min: min(wallFrame1),
                wallSettledMin: min(wallSettled), wallSettledMed: med(wallSettled), settledSkipPct: settledSkip,
                hasTimestamp: gpu.hasTimestamp, cold: [], settled: null };
  if (!gpu.hasTimestamp) return out;
  gpu.profileStages = true;
  const frames = [];
  for (let r = 0; r < reps; r++) {
    gpu.clearHash();
    await dev.queue.onSubmittedWorkDone();
    for (let f = 0; f < 16; f++) {
      d.renderOnce();
      const p = await gpu.pfPromise;
      (frames[f] = frames[f] || []).push(p);
    }
  }
  const keys = new Set();
  for (const fr of frames) for (const p of fr) for (const k of Object.keys(p)) keys.add(k);
  for (let f = 0; f < 16; f++) {
    const row = {};
    for (const k of keys) row[k] = med(frames[f].map(p => p[k] || 0));
    out.cold.push(row);
  }
  for (let f = 0; f < 96; f++) { d.renderOnce(); await gpu.pfPromise; }
  const st = [];
  for (let f = 0; f < 12; f++) { d.renderOnce(); st.push(await gpu.pfPromise); }
  const srow = {};
  for (const k of keys) srow[k] = med(st.map(p => (p && p[k]) || 0));
  out.settled = srow;
  gpu.profileStages = false;
  return out;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tiers", default="high")
    ap.add_argument("--scenes", default="gallery")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    handler = functools.partial(type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None}),
                                directory=str(Path(args.root).resolve()))
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    errs = []
    res = {"tag": args.tag, "root": str(Path(args.root).resolve()), "runs": {}}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=[
                "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=metal",
                "--ignore-gpu-blocklist", "--enable-dawn-features=allow_unsafe_apis"])
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errs.append(str(e)))
            page.goto(f"http://127.0.0.1:{port}/webgpu.html", wait_until="networkidle")
            page.wait_for_function("() => window.wgpuDemo !== undefined", timeout=30000)
            for scene in args.scenes.split(","):
                for tier in args.tiers.split(","):
                    r = page.evaluate(PROFILE_JS, {"scene": scene, "tier": tier, "reps": args.reps})
                    res["runs"][f"{scene}/{tier}"] = r
                    print(f"\n== {scene} / {tier} ==  wall cold16 min {r['wallColdMin']:.2f} ms/f (med {r['wallColdMed']:.2f}), "
                          f"frame-1 alone {r['wallFrame1Min']:.2f} ms, settled min {r['wallSettledMin']:.2f} ms/f, skip {r['settledSkipPct']:.1f}%")
                    if r["cold"]:
                        keys = [k for k in r["cold"][0].keys() if k != "total"] + ["total"]
                        print("frame | " + " | ".join(f"{k:>10s}" for k in keys))
                        for f in (0, 1, 3, 7, 15):
                            print(f"{f + 1:5d} | " + " | ".join(f"{r['cold'][f].get(k, 0):10.3f}" for k in keys))
                        mean = {k: sum(fr.get(k, 0) for fr in r["cold"]) / 16 for k in keys}
                        print(" mean | " + " | ".join(f"{mean[k]:10.3f}" for k in keys))
                        print(" setl | " + " | ".join(f"{r['settled'].get(k, 0):10.3f}" for k in keys))
                        r["coldMean"] = mean
            browser.close()
    finally:
        srv.shutdown()
    res["errors"] = errs
    out = HERE / "output" / "nextgen" / f"profile_{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nerrors: {len(errs)}")
    for e in errs[:6]:
        print("  ", e[:300])


if __name__ == "__main__":
    main()
