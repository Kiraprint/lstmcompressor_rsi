import cProfile, pstats, sys, io
sys.path.insert(0, ".")
from codec.config import Config
from codec.core import run
cfg = Config.load("config.json").replace(n_streams=128)
raw = open("/tmp/s30k", "rb").read()
r = run(raw, cfg, compress=True)
pr = cProfile.Profile(); pr.enable()
d = run(r["payload"], cfg, compress=False, alphabet=r["alphabet"], length=len(raw))
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14)
print(s.getvalue()); print("match", d["data"] == raw)
