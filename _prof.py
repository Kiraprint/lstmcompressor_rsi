import cProfile, pstats, sys, io
sys.path.insert(0, ".")
from codec.config import Config
from codec.core import run
cfg = Config.load("config.json")
raw = open("/tmp/s30k", "rb").read()
pr = cProfile.Profile(); pr.enable()
r = run(raw, cfg, compress=True)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
print(s.getvalue())
