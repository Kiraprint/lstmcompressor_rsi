"""Онлайн-нейросетевой байтовый кодек: LSTM + байесовское переключение n-грамм.

Всё в одном модуле, как в исходной работе (main.py + ArithmeticCoder.py).

Формат потока ``NSCC1``::

    magic   b"NSCC1"                        5 байт
    u16     длина бинарного заголовка
    header  длина файла, маска алфавита, 12 гиперпараметров, имя архитектуры
    AC      арифметически закодированные данные

Файл режется на ``n_streams`` непрерывных кусков. Все потоки предсказываются
одним батчем, каждый символ кодируется арифметическим кодером, после чего
делается один шаг SGD. Веса модели в поток не передаются: декодер повторяет ту
же траекторию обучения по уже декодированным байтам.

Предсказание — линейная смесь ``p = sum_e w_e p_e`` восьми экспертов: LSTM и
семь байтовых n-грамм (порядки 1..6 и 8). Веса ``w`` обновляются апостериором
Байеса с фиксированной примесью ``alpha``, убывающей линейно по ходу файла.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ArithmeticCoder import (ArithmeticDecoder, ArithmeticEncoder, BitInputStream,
                             BitOutputStream)


# ==========================================================================
# КОНФИГУРАЦИЯ
# ==========================================================================

"""Configuration for the online neural text codec.

Every field here is a *decoder-symmetric* hyper-parameter: the same value is used by
the encoder and the decoder, so nothing has to be transmitted except the byte
alphabet (a 256-bit mask) and the file length.
"""


import dataclasses
import json
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    """Гиперпараметры кодека. Всё, что нужно для декодирования, лежит в заголовке кадра."""

    # ---- геометрия цикла -----------------------------------------------
    n_streams: int = 128          # потоков (размер батча)
    seq_len: int = 13             # окно BPTT
    seed: int = 1234

    # ---- нейронный эксперт ---------------------------------------------
    emb: int = 150
    hidden: int = 768
    layers: int = 1

    # ---- оптимизация ----------------------------------------------------
    lr: float = 5e-3
    lr_end: float = 1e-4
    beta1: float = 0.0
    beta2: float = 0.9999
    eps: float = 1e-5
    clip: float = 3.0
    weight_decay: float = 0.0
    sched: str = "linear"         # linear | cosine | const
    optimizer: str = "adam"       # adam | muon
    muon_lr_scale: float = 1.0
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5

    # ---- байесовское переключение n-грамм -------------------------------
    orders: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8)
    count_prior: float = 0.0      # сглаживание таблиц (0 = MLE)
    switch_alpha: float = 0.95    # начальная примесь fixed-share
    switch_alpha_end: float = 0.02
    bayes_init_nn: float = 0.125  # веса на старте: равномерно

    # ---- арифметическое кодирование -------------------------------------
    freq_scale: int = 1 << 24

    # ---- устройство ------------------------------------------------------
    device: str = "cuda"

    def replace(self, **kw) -> "Config":
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["orders"] = list(self.orders)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        d = dict(d)
        if "orders" in d:
            d["orders"] = tuple(d["orders"])
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

# ==========================================================================
# НЕЙРОННЫЕ ЭКСПЕРТЫ
# ==========================================================================

"""Neural experts for online (decoder-symmetric) byte modelling.

All models share one protocol so the codec loop is architecture agnostic::

    state = model.init_state(batch)
    logits, state = model(x, state)        # x: [B, T] ids -> logits: [B, V]
    state = model.detach(state)

The window ``T`` is recomputed from scratch at every stream position, exactly like the
reference implementation: gradients flow through ``T`` steps (truncated BPTT) and the
carried state is the only long-range channel.

``ssm``/``gdn``/``ssm_slots`` implement *linear attention* whose carried state is an
explicit matrix memory

    S_t = a_t * S_{t-1} + k_t v_t^T                            (gated linear attention)
    S_t = (I - b_t k_t k_t^T) a_t S_{t-1} + b_t v_t k_t^T       (gated delta rule, GDN-2)

``S_t`` is literally a set of ``d_v`` reference vectors ``S_t[:, j]`` spanned by the keys
of the past; the read-out ``S_t^T q_t`` is a *reconstruction query* into that memory.
``*_slots`` variants add ``N`` further explicit reference vectors with soft addressing,
so the model can maintain a compressed set of prototypes rather than pure decay.
"""


import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_TAU_MIN = math.log(0.9)
LOG_TAU_MAX = math.log(1.1)


class _Base(nn.Module):
    """Shared temperature/readout plumbing of the reference implementation."""

    def __init__(self, vocab: int = 0, emb: int = 0, hidden: int = 0):
        super().__init__()
        self.vocab = int(vocab)
        self.emb = int(emb)
        self.hidden = int(hidden)
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.out = nn.Linear(self.hidden, self.vocab)

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.out(h)
        tau = torch.exp(torch.clamp(self.log_tau, LOG_TAU_MIN, LOG_TAU_MAX))
        return logits / tau

    def init_state(self, batch: int, device: torch.device):
        raise NotImplementedError

    def detach(self, state):
        return state


class LSTMNet(_Base):
    """Reference architecture (byte LSTM + 13-step BPTT)."""

    def __init__(self, vocab, emb, hidden, layers=1):
        super().__init__()
        # RNG draw order must match the reference implementation:
        # embedding -> LSTM -> output projection -> temperature
        self.vocab, self.emb, self.hidden = int(vocab), int(emb), int(hidden)
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.embedding = nn.Embedding(vocab, emb)
        self.rnn = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True)
        self.layers = layers
        self.out = nn.Linear(hidden, vocab)

    def init_state(self, batch, device):
        z = torch.zeros(self.layers, batch, self.hidden, device=device)
        return (z.clone(), z.clone())

    def detach(self, state):
        return (state[0].detach(), state[1].detach())

    def forward(self, x, state):
        out, st = self.rnn(self.embedding(x), state)
        return self._head(out[:, -1, :]), st


def build(vocab: int, cfg) -> nn.Module:
    """Эксперт-сеть одна: LSTM. Остальные архитектуры проверены и отвергнуты."""
    return LSTMNet(vocab, cfg.emb, cfg.hidden, cfg.layers)


# ==========================================================================
# СТАТИСТИЧЕСКИЕ ЭКСПЕРТЫ
# ==========================================================================

"""Fast statistical experts + geometric (log-linear) mixture.

The neural expert is a *slow* learner: on 100 kB it needs thousands of bytes to warm up,
during which an order-3 context model is far better.  Both regimes must be exploited.

Mixing rule (a proper geometric mixture, i.e. weights on the probability simplex)::

    log p(s) = sum_j a_j log p_j(s),      a = softmax(u),  a_j >= 0, sum_j a_j = 1

with expert 0 = the neural net, experts 1..k = order-k byte models, and the last expert =
an LZP match model.  Because the weights are constrained to a simplex the result is a
genuine interpolation: it can never be sharper than its sharpest member, which is what
broke the naive ``log p_nn + w * correction`` variant (that one double counts, since the
order models are informative in absolute terms, not as deviations from the net).

Weights are adapted by online gradient descent on the coding loss::

    d(-log p(sym))/du_j = a_j * (log p_j(sym) - E_p[log p_j])

Per-context weights (coding-step bucket) let the mixer prefer statistics early in the
stream and the neural net once it has learned.  Both passes see the same history, so the
decoder derives exactly the same weights: no side information is transmitted.

Everything is float64 on CPU so the two passes agree bit-exactly.
"""


import math
from typing import Dict, List, Optional, Sequence

import numpy as np


class Table:
    """Order-k counter as a growable matrix: one row per context, counts as float64.

    Batch scoring is a single fancy-index gather, so a step costs a few numpy calls
    instead of one Python call per (stream, model).
    """

    __slots__ = ("k", "V", "rows", "totals", "index", "n")

    def __init__(self, k: int, vocab: int):
        self.k = k
        self.V = vocab
        self.rows = np.zeros((256, vocab))
        self.totals = np.zeros(256)
        self.n = 0
        self.index: Dict[bytes, int] = {}

    def _find(self, hists) -> np.ndarray:
        """Context row per stream; unseen contexts get -1."""
        idx = self.index
        k = self.k
        out = np.full(len(hists), -1, dtype=np.int64)
        for i, h in enumerate(hists):
            out[i] = idx.get(h[-k:] if k else b"", -1)
        return out

    def probs(self, hists) -> tuple:
        """(ids, P) where P[i] is the MLE row or all zeros when unseen."""
        ids = self._find(hists)
        seen = ids >= 0
        P = np.zeros((len(hists), self.V))
        if seen.any():
            s = ids[seen]
            tot = self.totals[s][:, None]
            P[seen] = self.rows[s] / np.where(tot > 0, tot, 1.0)
        return ids, P

    def update(self, hists, syms) -> None:
        k = self.k
        idx = self.index
        for i, h in enumerate(hists):
            key = h[-k:] if k else b""
            j = idx.get(key)
            if j is None:
                if self.n == self.rows.shape[0]:
                    self.rows = np.concatenate([self.rows, np.zeros_like(self.rows)])
                    self.totals = np.concatenate([self.totals, np.zeros_like(self.totals)])
                j = self.n
                self.n += 1
                idx[key] = j
            self.rows[j, syms[i]] += 1.0
            self.totals[j] += 1.0

# ==========================================================================
# ОПТИМИЗАТОР MUON
# ==========================================================================

"""Muon optimizer (momentum + Newton-Schulz orthogonalisation) for the codec.

Muon is applied to 2-D recurrent / projection matrices; 1-D parameters and the
byte embedding keep Adam, which is the standard mixed recommendation.  The
optimizer is fully deterministic so encoder and decoder replay the same
trajectory.
"""


import math

import torch


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalise a 2-D gradient with the Newton-Schulz iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G
    if X.size(-2) > X.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


class MuonAdam(torch.optim.Optimizer):
    """Muon for matrices, Adam (beta1=0) for everything else."""

    def __init__(self, params, lr, betas=(0.0, 0.9999), eps=1e-5,
                 muon_lr_scale=1.0, momentum=0.95, ns_steps=5,
                 muon_params=None):
        params = list(params)
        muon_set = set(muon_params or [])
        self.muon_set = muon_set
        # group 0: Muon matrices, group 1: Adam params
        groups = [
            {"params": [p for p in params if p in muon_set], "lr": lr,
             "lr_scale": muon_lr_scale},
            {"params": [p for p in params if p not in muon_set], "lr": lr,
             "lr_scale": 1.0},
        ]
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps,
                                      momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if not group["params"]:
                continue
            lr = group["lr"] * group.get("lr_scale", 1.0)
            if group is self.param_groups[0]:
                momentum = group["momentum"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    if g.ndim > 2:
                        g = g.reshape(g.shape[0], -1)
                    state = self.state[p]
                    if not state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1 - momentum)
                    u = zeropower_via_newtonschulz5(buf, steps=ns_steps)
                    # standard Muon per-matrix scale: sqrt(max(rows/cols, 1))
                    scale = math.sqrt(max(1.0, u.shape[0] / u.shape[1]))
                    p.add_(u.reshape(p.shape), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    st = self.state[p]
                    if not st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"]
                    st["exp_avg"].mul_(beta1).add_(g, alpha=1 - beta1)
                    st["exp_avg_sq"].mul_(beta2).addcmul_(g, g, value=1 - beta2)
                    bc2 = 1 - beta2 ** t
                    denom = (st["exp_avg_sq"] / bc2).sqrt().add_(eps)
                    # beta1 == 0 (reference setting): no bias correction needed
                    p.addcdiv_(st["exp_avg"], denom, value=-lr)
        return loss


def build_optimizer(cfg, model, muon_params):
    """Return Adam (reference) or MuonAdam depending on cfg.optimizer."""
    if getattr(cfg, "optimizer", "adam") == "muon":
        return MuonAdam(
            model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
            eps=cfg.eps, muon_lr_scale=getattr(cfg, "muon_lr_scale", 1.0),
            momentum=getattr(cfg, "muon_momentum", 0.95),
            ns_steps=getattr(cfg, "muon_ns_steps", 5),
            muon_params=muon_params,
        )
    return torch.optim.Adam(model.parameters(), lr=cfg.lr,
                            betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
                            weight_decay=cfg.weight_decay)

# ==========================================================================
# КОДЕК: ЗАГОЛОВОК КАДРА, ЭКСПЕРТЫ, ЦИКЛ КОДИРОВАНИЯ
# ==========================================================================

"""Online neural + statistical byte codec.

Frame layout (self-describing, no assumption about file type)::

    magic   b"NSCC1"                      5 bytes
    u8      header length
    header  JSON {"len": N, "alphabet": [..], "cfg": {...}}
    AC      arithmetic-coded payload

The file is split into ``n_streams`` contiguous chunks (one batch slot each, exactly like
the reference implementation).  Every slot codes exactly ``ceil(N/n)`` symbols; positions
past EOF are coded as a deterministic dummy (index 0) so both passes issue *identical*
arithmetic-coder operations.

Each slot keeps its own recurrent state and byte history.  All slots are predicted in one
batched forward pass; the neural distribution is geometrically mixed with fast statistical
experts (order-1..k models and an LZP match model), arithmetic coded, and then one SGD step
is taken.  The decoder replays the same computation: no model weights are transmitted.
"""


import io
import json
import os
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ArithmeticCoder import (ArithmeticDecoder, ArithmeticEncoder, BitInputStream,
                             BitOutputStream)

MAGIC = b"NSCC1"
ARCH_NAME = b"lstm"


def encode_frame(payload: bytes, length: int, alphabet: Sequence[int],
                 cfg: Config) -> bytes:
    import struct
    mask = bytearray(32)
    for b in alphabet:
        mask[b >> 3] |= 1 << (b & 7)
    fields = (cfg.n_streams, cfg.seq_len, cfg.hidden, cfg.emb, cfg.layers,
              0, 0, cfg.seed, 1, int(cfg.freq_scale), 0, 0)
    head = length.to_bytes(5, "big") + bytes(mask) + struct.pack(">12I", *fields)            + ARCH_NAME.ljust(16, b"\x00")
    return MAGIC + len(head).to_bytes(2, "big") + head + payload


def decode_frame(blob: bytes) -> Tuple[Dict, bytes]:
    import struct
    if blob[:5] != MAGIC:
        raise ValueError("bad magic")
    n = int.from_bytes(blob[5:7], "big")
    h = blob[7:7 + n]
    length = int.from_bytes(h[:5], "big")
    mask = h[5:37]
    alphabet = [b for b in range(256) if mask[b >> 3] & (1 << (b & 7))]
    f = struct.unpack(">12I", h[37:85])
    arch = h[85:101].rstrip(b"\x00").decode()
    head = {"len": length, "alphabet": alphabet, "arch": arch,
            "n_streams": f[0], "seq_len": f[1], "hidden": f[2],
            "emb": f[3], "layers": f[4], "heads": f[5], "slots": f[6],
            "seed": f[7], "mixer": bool(f[8]), "freq_scale": f[9],
            }
    return head, blob[7 + n:]


def _cumfreq(probs: np.ndarray, scale: int) -> np.ndarray:
    q = (probs * scale).astype(np.int64) + 1   # reference: +1 after truncation
    return np.cumsum(q, dtype=np.int64)


class FastExperts:
    """Эксперты: сеть + байтовые n-граммы, смесь считается одним numpy-einsum."""

    def __init__(self, cfg: Config, vocab: int, n_streams: int):
        self.V = vocab
        self.n = n_streams
        self.orders = [Table(k, vocab) for k in cfg.orders]
        self.E = 1 + len(self.orders)
        self.alpha = float(cfg.switch_alpha)
        self.alpha_start = float(cfg.switch_alpha)
        self.alpha_end = float(cfg.switch_alpha_end)
        self.w = np.full((n_streams, self.E), (1.0 - cfg.bayes_init_nn) / (self.E - 1))
        self.w[:, 0] = cfg.bayes_init_nn
        self.pk = np.zeros((n_streams, self.E, vocab))

    def set_alpha(self, step: int, total: int) -> None:
        """Линейный спад примеси: explore -> exploit."""
        t = min(max(0, step), max(1, total)) / max(1, total)
        self.alpha = self.alpha_start + (self.alpha_end - self.alpha_start) * t

    def bayes_probs(self, logp_nn: np.ndarray, hists) -> np.ndarray:
        """p = sum_e w_e p_e: линейная смесь распределений с текущими весами."""
        pk = self.pk
        np.exp(logp_nn, out=pk[:, 0, :])
        for e, m in enumerate(self.orders, start=1):
            _, P = m.probs(hists)
            pk[:, e, :] = P
        p = np.einsum("be,bev->bv", self.w, pk)
        p /= p.sum(axis=1, keepdims=True)
        return p

    def bayes_update(self, syms: Sequence[int]) -> None:
        """Апостериор Байеса плюс равномерная примесь (fixed-share)."""
        b = np.arange(len(syms))
        post = self.w * self.pk[b, :, syms]
        tot = post.sum(axis=1, keepdims=True)
        bad = (tot <= 0.0).ravel()
        if bad.any():
            post[bad] = 1.0
            tot = post.sum(axis=1, keepdims=True)
        self.w = (1.0 - self.alpha) * (post / tot) + self.alpha / self.E
        self.w /= self.w.sum(axis=1, keepdims=True)

    def update_counts(self, hists, syms) -> None:
        for m in self.orders:
            m.update(hists, syms)


def _lr(cfg: Config, step: int, total: int) -> float:
    total = max(1, total)
    t = min(max(0, step), total) / total
    if cfg.sched == "cosine":
        return cfg.lr_end + (cfg.lr - cfg.lr_end) * 0.5 * (1 + math.cos(math.pi * t))
    if cfg.sched == "const":
        return cfg.lr
    return cfg.lr_end + (cfg.lr - cfg.lr_end) * (1.0 - t)


def run(data, cfg: Config, compress: bool, alphabet: Optional[Sequence[int]] = None,
        length: int = -1, verbose: bool = False) -> Dict:
    """Compress ``data`` (bytes) or decompress ``data`` (the payload)."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    raw = bytes(data)
    if compress:
        length = len(raw)
    elif length < 0:
        raise ValueError("length is required for decompression")
    if alphabet is None:
        alphabet = sorted(set(raw))
    V = len(alphabet)
    lut = np.zeros(256, dtype=np.int64)
    for i, b in enumerate(alphabet):
        lut[b] = i

    n = min(cfg.n_streams, max(1, length))
    slice_len = math.ceil(length / n)
    steps = slice_len   # reference: while pos < ceil(N/n)
    T = cfg.seq_len

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build(V, cfg).to(device)
    # Muon orthogonalises the recurrent matrices; Adam handles embedding/bias/temperature.
    muon_params = ([p for name, p in model.named_parameters()
                    if name in ("rnn.weight_ih_l0", "rnn.weight_hh_l0")
                    or name == "rnn.weight_ih_l0"] if cfg.optimizer == "muon" else [])
    opt = build_optimizer(cfg, model, muon_params)

    if compress:
        out = io.BytesIO()
        coder = ArithmeticEncoder(32, BitOutputStream(out))
    else:
        out = None
        coder = ArithmeticDecoder(32, BitInputStream(io.BytesIO(raw)))
        raw = bytearray(length)

    hists: List[bytearray] = [bytearray() for _ in range(n)]
    cursors = [i * slice_len for i in range(n)]
    experts = FastExperts(cfg, V, n)
    state = model.init_state(n, device)

    scale = cfg.freq_scale
    uf = _cumfreq(np.full(V, 1.0 / V), scale)

    first = np.zeros(n, dtype=np.int64)
    for i in range(n):
        k = 0
        if cursors[i] < length:
            if compress:
                k = lut[raw[cursors[i]]]
                coder.write(uf, k)
            else:
                k = int(coder.read(uf))
                raw[cursors[i]] = alphabet[k]
            cursors[i] += 1
        first[i] = k
        hists[i].append(k)

    seq = torch.tensor(first, dtype=torch.long, device=device).view(n, 1).repeat(1, T)

    t0 = time.time()
    total_bits = 0.0
    n_coded = 0
    _DBG = [0.0, 0.0]
    curve: List[Tuple[int, float]] = []

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = _lr(cfg, step, steps)
        logits, new_state = model(seq, state)
        # one log_softmax serves both the coder (log p) and the SGD step; a single
        # host transfer, and no exp/log round-trip in numpy
        logp_t = torch.log_softmax(logits, dim=1)
        logp_nn = logp_t.detach().cpu().numpy()
        probs_nn = np.exp(logp_nn)

        experts.set_alpha(step, steps)
        p = experts.bayes_probs(logp_nn, [bytes(h) for h in hists])

        old_h = [bytes(h) for h in hists]
        old_l = [len(h) for h in hists]
        syms = np.zeros(n, dtype=np.int64)
        masks = np.zeros(n, dtype=np.float64)
        for i in range(n):
            pi = p[i]
            fr = _cumfreq(pi, scale)
            if cursors[i] < length:
                if compress:
                    k = lut[raw[cursors[i]]]
                    coder.write(fr, k)
                else:
                    k = int(coder.read(fr))
                    raw[cursors[i]] = alphabet[k]
                masks[i] = 1.0
                total_bits += -math.log2(max(pi[k], 1e-300))
                n_coded += 1
                cursors[i] += 1
            else:
                # reference: out-of-range positions are not coded at all
                k = 0
            syms[i] = k
            hists[i].append(k)

        experts.bayes_update(syms)
        experts.update_counts(old_h, syms)

        if os.environ.get("CODEC_DEBUG") and masks.sum():
            _DBG[0] += -math.log2(max(float(np.prod(p[np.arange(n), syms][masks > 0])), 1e-300))
            _DBG[1] += masks.sum()
            if step % 32 == 0:
                print(f"  [dbg] {step} coder={total_bits/max(1,n_coded):.4f} "
                      f"model={_DBG[0]/max(1,_DBG[1]):.4f}", flush=True)
        if os.environ.get("CODEC_DEBUG") and step in (7,127,255):
            print("  [dbg2]",step,"bpb",round(total_bits/max(1,n_coded),5),"zero",opt.param_groups[0]["lr"],flush=True)
        if n_coded and step % 128 == 0:
            curve.append((step, total_bits / n_coded))
            if os.environ.get("CODEC_DEBUG"):
                print(f"  [dbg] step={step} coder_bpb={total_bits/n_coded:.4f}", flush=True)

        sym_t = torch.tensor(syms, dtype=torch.long, device=device)
        sel = logp_t.gather(1, sym_t.view(-1, 1)).view(-1)
        m = torch.tensor(masks, dtype=torch.float32, device=device)
        if m.sum() > 0:
            # sum, not mean: this is the reference implementation's gradient scale
            loss = -(sel * m).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()

        seq = torch.cat([seq[:, 1:], sym_t.view(n, 1)], dim=1).detach()
        state = model.detach(new_state)

    if compress:
        coder.finish()
        while coder.output.numbitsfilled != 0:   # pad the trailing partial byte
            coder.output.write(0)
    payload = out.getvalue() if compress else None
    return {"elapsed": time.time() - t0, "bits": total_bits, "n": n_coded,
            "bpb": total_bits / max(1, n_coded), "curve": curve,
            "payload": payload, "alphabet": alphabet, "data": bytes(raw)}

# ==========================================================================
# КОМАНДНАЯ СТРОКА
# ==========================================================================

#!/usr/bin/env python
"""Command-line entry point: compression + decompression + verification."""

import argparse
import hashlib
import json
import os
import time



def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    """Точка входа: сжатие, распаковка и сверка MD5."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--input", default="data/enwik5")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    src = args.input
    dst = args.output or src + "_rsi.dat"
    back = dst + ".dec"

    raw = open(src, "rb").read()
    t0 = time.time()
    r = run(raw, cfg, compress=True)
    blob = encode_frame(r["payload"], len(raw), r["alphabet"], cfg)
    with open(dst, "wb") as f:
        f.write(blob)
    t_enc = time.time() - t0

    head, payload = decode_frame(blob)
    t1 = time.time()
    r2 = run(payload, cfg, compress=False, alphabet=head["alphabet"],
             length=head["len"])
    out = r2["data"]
    t_dec = time.time() - t1
    with open(back, "wb") as f:
        f.write(out)

    ok = bytes(out) == raw
    ratio = len(raw) / len(blob)
    res = {"success": ok, "ratio": round(ratio, 4),
           "compressed": len(blob), "original": len(raw),
           "encode_s": round(t_enc, 2), "decode_s": round(t_dec, 2),
           "total_s": round(t_enc + t_dec, 2), "bpb": round(r["bpb"], 4),
           "arch": ARCH_NAME.decode(), "md5": md5(back)}
    with open("result.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    if not ok:
        raise SystemExit("decompression mismatch")


if __name__ == "__main__":
    main()
