#!/usr/bin/env python3
"""Презентация (16:9, русский): титул, схема, формула переключения."""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).parent
res = json.loads((R / "final_results.json").read_text())
by = {r["name"]: r for r in res}
base = by["baseline_reference"]
final = by["H_LSTM_Muon_bayes_FINAL"]

_ts = R / "timing_stats.json"
stats = json.loads(_ts.read_text()) if _ts.exists() else {}
paired = stats.get("H_LSTM_Muon_bayes_FINAL", {}).get("median_paired_ratio", 1.15)
gain = (final["ratio"] / base["ratio"] - 1) * 100

PREAMBLE = r'''#set page(width: 25.4cm, height: 14.29cm, margin: (x: 1.5cm, y: 1.1cm))
#set text(font: "DejaVu Sans", size: 13pt, fill: luma(30))
#set par(justify: true, leading: 1.22em)
#show heading.where(level: 1): it => block(below: 0.7em)[
  #text(size: 20pt, weight: "bold", fill: rgb("#1a3a5c"))[#it.body]
]
'''

slides = []

# ------------------------------------------------------------------ 1. title --
slides.append(f"""#v(3.0cm)
#align(center)[
#text(size: 28pt, weight: "bold", fill: rgb("#1a3a5c"))[Нейросжатие текста] \\
#v(0.6em)
#text(size: 15pt)[онлайн LSTM + байесовское переключение экспертов] \\
#v(1.8em)
#text(size: 13pt)[*{final["ratio"]:.4f}×* на enwik5 (100 000 байт) — *{gain:+.1f} %* \\
{final["bytes"]} байт, время в бюджете, восстановление байт-в-байт] \\
#v(2.0em)
#text(size: 11.5pt, fill: luma(90))[Федорин Кирилл Вячеславович · М4145 · eabelyaev\\@itmo.ru]
]""")

# -------------------------------------------------------------- 2. structure --
slides.append(f"""= Что мы сделали

#grid(columns: (1fr, 1fr), gutter: 1.3em,
[
  #figure(image("figs/structure.png", height: 8.6cm))
],[
  #figure(image("figs/batch.png", height: 8.6cm))
])

#set text(size: 9.5pt)
Кодек не тронут: LSTM предсказывает байт, кодер платит $L = sum_t -log_2 p (x_t | x_(<t))$,
после символа — шаг SGD. Добавлен *один блок*: переключение между восемью
распределениями. Все 256 потоков идут одним батчем, внутри потока — строго
последовательно.""")

# ---------------------------------------------------------------- 3. formula --
slides.append(f"""= Байесовское переключение: что складываем

#grid(columns: (1.02fr, 1fr), gutter: 1.5em,
[
  #set text(size: 11pt)
  Каждый эксперт даёт своё распределение на алфавите файла (155 символов):

  #align(center)[$ p_e = p_e (x_t | x_(<t)) , quad e = 0 ... 7 $]

  #v(0.2em)
  Смесь и её вес в ней:

  #align(center)[$ p = sum_(e=0)^7 w_e p_e , quad w_e >= 0 , quad sum_e w_e = 1 $]

  #v(0.2em)
  Обновление после того, как символ $s = x_t$ закодирован:

  #align(center)[$ w_e <- (1 - alpha) (w_e p_e (s)) / (p(s)) + alpha / 8 $]

  #v(0.2em)
  #align(center)[$ alpha (k) = alpha_0 + (alpha_1 - alpha_0) k slash T $]
],[
  #set text(size: 8.8pt)
  *$p_e$ — восемь экспертов.* $p_0$ — LSTM, $p_1 ... p_7$ — байтовые n-граммы
  порядков 1, 2, 3, 4, 5, 6, 8. Каждый даёт распределение на 155 символах.
  Таблицы n-грамм и веса сети общие на все потоки, $w$ — свой у каждого.

  #v(0.4em)
  *Почему байесовский.* $w_e p_e (s)$ — правдоподобие символа, деление на
  $p(s)$ нормирует. Без примеси это формула Байеса на каждом символе:
  $w$ — постериор, а не обучаемый параметр.

  #v(0.4em)
  *Откуда.* Постериор плюс равномерная примесь — это fixed-share
  (Herbster–Warmuth, 1998): так можно вернуться к проигравшему эксперту.
  Та же $alpha$-смесь — в prequential-кодировании (Blier–Ollivier, 2018);
  сам prequential-код — (Dawid, 1984).

  #v(0.4em)
  *$alpha$ не учится градиентом.* Это расписание, заданное руками и одинаковое
  у кодера и декодера: $0.95 -> 0.02$. Большая $alpha$ в начале стирает
  начальные веса, малая в конце держит их стабильными.
])""")

# ----------------------------------------------------------- 4. reproduction --
slides.append(f"""= Запуск

Исходный код и инструкция: #link("https://github.com/Kiraprint/lstmcompressor_rsi")[github.com/Kiraprint/lstmcompressor_rsi]

#v(0.3em)
#block(fill: rgb("#f2f5f8"), inset: 10pt, radius: 5pt, width: 100%)[
#set text(size: 9.5pt)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements.txt
uv run --python .venv python -m codec.cli --config config.json --input data/enwik5
```
]

#v(0.2em)
#set text(size: 10pt)
Одной командой: `bash run.sh` — создаёт окружение, кодирует, декодирует и сверяет
MD5. Итоговая конфигурация: LSTM 768, 256 потоков, окно 13, Muon (масштаб 4),
cosine $5e-3 -> 1e-4$, n-граммы 1–6 и 8, байесовское переключение
$alpha: 0.95 -> 0.02$. Без GPU кодек работает на CPU, но примерно в 20 раз медленнее.

#v(0.5em)
#align(center)[#text(size: 13pt)[*{final["ratio"]:.4f}× · {final["bytes"]} Б · {gain:+.1f} % · MD5 совпал*]]""")

doc = PREAMBLE + "\n\n#pagebreak()\n".join(slides) + "\n"
(R / "slides.typ").write_text(doc, encoding="utf-8")
print("slides.typ", len(doc), "bytes,", len(slides), "slides")
