"""Dump per-position predictions of the online LSTM (no coder), for offline mixing."""
import json, math, sys
import numpy as np, torch
sys.path.insert(0, ".")
from codec.config import Config
from codec.core import _cumfreq
from codec import nn as nnm
from codec.optim import build_optimizer

cfg = Config.load("config.json")
raw = open("data/enwik5", "rb").read()
length = len(raw)
alphabet = sorted(set(raw)); V = len(alphabet)
lut = np.zeros(256, dtype=np.int64)
for i, b in enumerate(alphabet): lut[b] = i

n = min(cfg.n_streams, length); slice_len = math.ceil(length / n); steps = slice_len; T = cfg.seq_len
device = torch.device(cfg.device)
torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
model = nnm.build(cfg.arch, V, cfg).to(device)
muon = [p for nm, p in model.named_parameters() if nm in ("rnn.weight_ih_l0", "rnn.weight_hh_l0")]
opt = build_optimizer(cfg, model, muon)

state = model.init_state(n, device)
cursors = [i * slice_len for i in range(n)]
chronic = [bytearray() for _ in range(n)]
first = np.zeros(n, dtype=np.int64)
for i in range(n):
    if cursors[i] < length:
        first[i] = lut[raw[cursors[i]]]; cursors[i] += 1
    chronic[i].append(first[i])
seq = torch.tensor(first, dtype=torch.long, device=device).view(n, 1).repeat(1, T)

P = np.zeros((length, V), dtype=np.float32)   # P[global_pos] = p_nn
from codec.core import _lr
for step in range(steps):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups: g["lr"] = _lr(cfg, step, steps)
    logits, new_state = model(seq, state)
    probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
    syms = np.zeros(n, dtype=np.int64); masks = np.zeros(n, dtype=np.float64)
    for i in range(n):
        pos = cursors[i]
        if pos < length:
            k = lut[raw[pos]]
            P[pos] = probs[i]
            masks[i] = 1.0; cursors[i] += 1
        else:
            k = 0
        syms[i] = k; chronic[i].append(k)
    sym_t = torch.tensor(syms, dtype=torch.long, device=device)
    sel = torch.softmax(logits, dim=1).gather(1, sym_t.view(-1, 1)).view(-1).clamp_min(1e-7)
    m = torch.tensor(masks, dtype=torch.float32, device=device)
    if m.sum() > 0:
        loss = -(torch.log(sel) * m).sum(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip); opt.step()
    seq = torch.cat([seq[:, 1:], sym_t.view(n, 1)], dim=1).detach()
    state = model.detach(new_state)

np.save("/tmp/P_lstm.npy", P)
np.save("/tmp/lut_alphabet.npy", np.array(alphabet))
json.dump({"V": V, "n": n}, open("/tmp/P_meta.json", "w"))
print("dumped", P.shape)
