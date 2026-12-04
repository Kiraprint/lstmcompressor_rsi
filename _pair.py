#!/usr/bin/env python3
"""Paired timing: baseline and our codec alternate in the same host state.

Absolute seconds drift by up to 2x on this host (GPU shared with other processes),
so the only defensible number is the ratio measured inside one repetition.

    .venv/bin/python _pair.py [reps]
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PY = str(ROOT / ".venv" / "bin" / "python")
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
CFG_JSON = (ROOT / "config.json").read_text()

OUR_CMD = f"""
import sys, json, time
sys.path.insert(0, {str(ROOT)!r})
from codec.config import Config
from codec.core import run, encode_frame, decode_frame
cfg = Config.load({str(ROOT / 'config.json')!r})
raw = open({str(ROOT / 'data' / 'enwik5')!r}, 'rb').read()
t0 = time.time(); r = run(raw, cfg, compress=True); t1 = time.time()
frame = encode_frame(r['payload'], len(raw), r['alphabet'], cfg)
head, payload = decode_frame(frame)
d = run(payload, cfg, compress=False, alphabet=head['alphabet'], length=head['len'])
t2 = time.time()
print(json.dumps({{'enc': t1-t0, 'dec': t2-t1, 'bytes': len(frame),
                  'ok': d['data'] == raw}}))
"""


def run(cmd, cwd=ROOT):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"failed: {cmd}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return p.stdout


def baseline():
    run([PY, "main.py"], ROOT / "bench_baseline")
    d = json.loads((ROOT / "bench_baseline" / "results.json").read_text())
    return d["time_spent"]


def ours():
    out = run([PY, "-c", OUR_CMD])
    d = json.loads(out[out.index("{"):])
    return d["enc"] + d["dec"], d


rows = []
for rep in range(1, REPS + 1):
    b = baseline()
    o, d = ours()
    rows.append((b, o, d))
    print(f"rep {rep}: baseline {b:.2f} s | ours {o:.2f} s "
          f"(enc {d['enc']:.1f} + dec {d['dec']:.1f}) | "
          f"ratio {o / b:.2f}x | bytes {d['bytes']} ok {d['ok']}", flush=True)

ratios = [o / b for b, o, _ in rows]
res = {
    "reps": REPS,
    "baseline_s": [round(b, 2) for b, _, _ in rows],
    "ours_s": [round(o, 2) for _, o, _ in rows],
    "paired_ratio": [round(r, 3) for r in ratios],
    "median_ratio": round(statistics.median(ratios), 3),
    "budget_ratio": 1.5,
    "bytes": rows[-1][2]["bytes"],
    "ok": all(d["ok"] for *_, d in rows),
    "verdict": "within" if statistics.median(ratios) <= 1.5 else "over",
}
print(json.dumps(res, indent=1))
(ROOT / "pair_result.json").write_text(json.dumps(res, indent=2) + "\n")
