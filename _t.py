import sys, json, time
sys.path.insert(0, ".")
from codec.config import Config
from codec.core import run, encode_frame, decode_frame
ov = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
cfg = Config.load("config.json").replace(**ov)
raw = open("data/enwik5", "rb").read()
t0 = time.time(); r = run(raw, cfg, compress=True); t1 = time.time()
fr = encode_frame(r["payload"], len(raw), r["alphabet"], cfg)
head, pl = decode_frame(fr)
d = run(pl, cfg, compress=False, alphabet=head["alphabet"], length=head["len"])
t2 = time.time()
print(f"{json.dumps(ov):55s} bytes={len(fr)} ratio={len(raw)/len(fr):.4f} "
      f"enc={t1-t0:.1f} dec={t2-t1:.1f} tot={t2-t0:.1f} ok={d['data']==raw}")
