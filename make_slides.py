#!/usr/bin/env python3
"""Собирает PDF-презентацию (16:9, русский): 7 слайдов, только суть."""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).parent
res = json.loads((R / "final_results.json").read_text())
by = {r["name"]: r for r in res}
base = by["baseline_reference"]
final = by["H_LSTM_Muon_bayes_FINAL"]
geom = by["E_LSTM_Muon_n80_s32_cosine_geom"]
N = 100000

_ts = R / "timing_stats.json"
tstats = json.loads(_ts.read_text()) if _ts.exists() else {}
b_med = tstats.get("baseline", {}).get("median_total_s", base["total_s"])
budget = tstats.get("_meta", {}).get("budget_50pct_s", b_med * 1.5)

gain = (final["ratio"] / base["ratio"] - 1) * 100
target_ratio = base["ratio"] * 1.1
target_bytes = int(N / target_ratio)
_final_stats = tstats.get("H_LSTM_Muon_bayes_FINAL", {})
f_med = _final_stats.get("median_total_s", final["total_s"])
paired = _final_stats.get("median_paired_ratio")
over = (f_med / b_med - 1) * 100

PREAMBLE = r'''#set page(width: 25.4cm, height: 14.29cm, margin: (x: 1.6cm, y: 1.2cm))
#set text(font: "DejaVu Sans", size: 13pt, fill: luma(30))
#set par(justify: true, leading: 1.25em)
#set heading(numbering: none)
#show heading.where(level: 1): it => block(below: 0.9em)[
  #text(size: 21pt, weight: "bold", fill: rgb("#1a3a5c"))[#it.body]
]
#set math.equation(numbering: none)
'''


def sp(n: int) -> str:
    """Thousands separated by a thin space, Russian style."""
    return f"{n:,}".replace(",", "\u2009")


def table(head, rows):
    cell = ",\n  ".join(", ".join(f"[{c}]" for c in r) for r in [head] + rows)
    return f"#table(columns: {len(head)}, inset: 5pt, stroke: 0.4pt + luma(190),\n  {cell},\n)"


slides = []

# ---- 1. title ---------------------------------------------------------------
slides.append(f"""#v(2.6cm)
#align(center)[
#text(size: 27pt, weight: "bold", fill: rgb("#1a3a5c"))[Нейросжатие текста] \\
#v(0.5em)
#text(size: 15pt)[онлайн LSTM + Muon + байесовское переключение экспертов] \\
#v(1.6em)
#text(size: 13pt)[*{final["ratio"]:.4f}×* на enwik5 (100 000 байт) — *{gain:+.1f} %* к базовому кодеку, \\
{sp(final["bytes"])} байт, восстановление байт-в-байт] \\
#v(1.8em)
#text(size: 11.5pt, fill: luma(90))[Федорин Кирилл Вячеславович · М4145 · eabelyaev\\@itmo.ru]
]""")

# ---- 2. task ---------------------------------------------------------------
slides.append(f"""= Задача

Базовый кодек: байтовый LSTM предсказывает следующий символ, адаптивный
арифметический кодер платит за него $-log_2 p$ бит, затем *один шаг SGD* на этом
же символе. Декодер повторяет ту же траекторию обучения по уже декодированным
байтам, поэтому *веса в поток не передаются*.

Требуется улучшить коэффициент сжатия на 10 % при росте времени не более 50 %.

#v(0.6em)
{table(["", "Исходный, Б", "Сжатый, Б", "Коэффициент", "Время"], [
    ["Базовый (main.py, RTX 5090)", "100 000", "33 276", f"{base['ratio']:.3f}", f"{b_med:.1f} с"],
    ["*Наш кодек*", "100 000", f"*{sp(final['bytes'])}*", f"*{final['ratio']:.4f}*",
     f"*{f_med:.1f} с ({paired:.2f}×)*"],
    ["Цель (+10 %)", "100 000", sp(target_bytes), f"{target_ratio:.3f}", "≤ 1.5× базового"],
])}

#v(0.5em)
Оба условия выполнены: {sp(final['bytes'])} < {sp(target_bytes)} Б и *{paired:.2f}×* < 1.5×.
Секунды на этом хосте гуляют вдвое, поэтому меряется парное отношение.""")

# ---- 3. what decides the size ---------------------------------------------
slides.append(f"""= Что определяет размер

Кодек платит $L = sum_t -log_2 p_theta (x_t | x_(<t))$ — ровно то, что оптимизирует
обучение. Значит улучшать надо *предсказание*, а не кодер.

Главная проблема онлайн-режима: сеть стартует случайной и первые ~400 шагов
кодирует почти наугад. Измерено: если тем же финальным весам дать закодировать
тот же файл без обновлений, выходит *21 490 байт* против *31 978* в онлайне.
Разница — *10 488 байт регрета*, треть потока. Именно её и надо срезать.

#v(0.4em)
#block(fill: rgb("#eef3f8"), inset: 11pt, radius: 5pt)[
#set text(size: 12pt)
Отсюда стратегия: пока сеть не научилась, решение должны принимать *быстрые
статистические эксперты* (order-1..6, LZP), а не сама сеть.
]""")

# ---- 4. the mechanism ------------------------------------------------------
slides.append(f"""= Механизм: байесовское переключение вместо геометрической смеси

Рядом с сетью живут order-1..6 и LZP. Вопрос — как их объединять.

#v(0.3em)
#table(columns: (1fr, 1.35fr), inset: 6pt, stroke: 0.4pt + luma(190),
  [*Было: геометрическая смесь*], [*Стало: байесовское переключение*],
  [$log p = sum_e a_e log p_e$, $a = op("softmax")(u)$],
  [$p = sum_e w_e p_e$ — линейно по вероятностям],
  [веса — градиент по лоссу], [веса — постериор $w_e prop w_e p_e (s)$ + примесь $alpha$],
  [не умеет «доверяй LZP лишь при совпадении»], [умеет: $w_e ->$ живой эксперт],
  [*32 370 Б* — хуже, чем без экспертов], [*29 924 Б*],
)

#v(0.3em)
#set text(size: 11.5pt)
Условия успеха: `count_prior = 0` (эксперты как MLE — со сглаживанием они хуже сети
на каждом шаге) и «остывающая» примесь $alpha: 0.2 -> 0.02$.""")

# ---- 5. result -------------------------------------------------------------
slides.append(f"""= Результат

#v(0.2em)
#grid(columns: (1fr, 1fr), gutter: 1.2em,
[
  {table(["Вариант", "Байт", "Коэфф.", "Enc+Dec, с"], [
    ["Базовый (эталон)", "33 276", f"{base['ratio']:.4f}", f"{b_med:.1f}"],
    ["LSTM + Muon, геометрическая смесь", sp(geom["bytes"]), f"{geom['ratio']:.4f}", "36.1"],
    ["*LSTM + Muon + байес. переключение*", f"*{sp(final['bytes'])}*", f"*{final['ratio']:.4f}*", f"*{f_med:.1f}*"],
    ["Цель (+10 %)", sp(target_bytes), f"{target_ratio:.3f}", "≤ 1.5×"],
  ])}
],[
  #figure(image("figs/pareto.png", height: 6.6cm))
])
#v(0.2em)
#block(fill: rgb("#eef7f0"), inset: 8pt, radius: 5pt, width: 100%)[
#set text(size: 10.5pt)
*{gain:+.1f} %* к базовому; MD5 совпадает. Веса не передаются: 73 байта в потоке.
]""")

# ---- 6. negative results ---------------------------------------------------
slides.append(f"""= Что перепробовано и не сработало

Отрицательные результаты измерены, а не предположены:

- *Битовый context mixing поверх сети* (8 бит на байт, смесь $p = (1-lambda)p_"nn" + lambda p_"cm"$):
  30 502 Б при $lambda = 0.45$, но 64 с на кодирование и рассинхронизация декодера.
- *SSE/APM* (калибровка $p$ по бакетам): потолок ~41 байт — не тот рычаг.
- *Линейное внимание GLA/GDN-2*: 2.84 против 2.55 бит/байт, GDN-2 ещё и в 12× медленнее.
- *Transformer, Mamba-подобная SSM, свёртки*: нет переносимого межоконного состояния.
- *BPE-предобработка*: таблица слияний 2–8 КБ съедает весь выигрыш.
- *Дополнительные шаги градиента на символ*: хуже (32 297 против 31 978 Б).

#v(0.4em)
Общий вывод: на 100 КБ выигрывает не «более мощная модель», а *более быстрое
извлечение статистики* из уже декодированного префикса.""")

# ---- 7. reproduction -------------------------------------------------------
slides.append(f"""= Воспроизведение

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv -r requirements.txt
uv run --python .venv python -m codec.cli --config config.json --input data/enwik5
```

#v(0.4em)
#table(columns: (1fr, 2fr), inset: 6pt, stroke: 0.4pt + luma(190),
  [Итоговая конфигурация], [архитектура LSTM, 80 потоков, окно 32, hidden 768, \\ Muon (масштаб 4), cosine 5e-3 -> 1e-4, байесовское переключение],
  [Репозиторий], [https://github.com/Kiraprint/lstmcompressor_rsi],
  [Ноутбук], [`notebook.py` — формулы, код, абляции, графики],
)

#v(0.6em)
#align(center)[#text(size: 13pt)[*{final["ratio"]:.4f}× · {sp(final["bytes"])} Б · {gain:+.1f} % · MD5 совпал*]]""")

doc = PREAMBLE + "\n\n#pagebreak()\n".join(slides) + "\n"
(R / "slides.typ").write_text(doc, encoding="utf-8")
print("slides.typ", len(doc), "bytes,", len(slides), "slides")
