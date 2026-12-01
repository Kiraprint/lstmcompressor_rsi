#!/usr/bin/env python3
"""Fast, consistent evaluation for codec experiments.

Encodes data/enwik5 (or a given file) and prints the exact frame size, so every
candidate is measured the same way.  ``--full`` additionally decodes and verifies
the roundtrip.

    .venv/bin/python _bench.py                          # config.json, encode only
    .venv/bin/python _bench.py '{"mix_lr": 0.005}'      # with overrides
    .venv/bin/python _bench.py '{}' --full              # + roundtrip check
    .venv/bin/python _bench.py '{}' --data data/foo
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, ".")

from codec.config import Config
from codec.core import decode_frame, encode_frame, run

overrides = json.loads(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else {}
full = "--full" in sys.argv
data_path = "data/enwik5"
if "--data" in sys.argv:
    data_path = sys.argv[sys.argv.index("--data") + 1]

cfg = Config.load("config.json")
if overrides:
    cfg = cfg.replace(**overrides)

raw = open(data_path, "rb").read()
t0 = time.time()
r = run(raw, cfg, compress=True)
t_enc = time.time() - t0
frame = encode_frame(r["payload"], len(raw), r["alphabet"], cfg)

out = {
    "cfg": overrides,
    "orig": len(raw),
    "frame": len(frame),
    "ratio": round(len(raw) / len(frame), 4),
    "bpb": round(r["bpb"], 4),
    "enc_s": round(t_enc, 2),
}

if full:
    t0 = time.time()
    head, payload = decode_frame(frame)
    d = run(payload, cfg, compress=False, alphabet=head["alphabet"], length=head["len"])
    out["dec_s"] = round(time.time() - t0, 2)
    out["match"] = d["data"] == raw

print(json.dumps(out))
print(f"frame={out['frame']}  ratio={out['ratio']}  bpb={out['bpb']}  enc={out['enc_s']}s"
      f"{'  MATCH=' + str(out['match']) if full else ''}", file=sys.stderr)
