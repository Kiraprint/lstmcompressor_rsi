#!/usr/bin/env python3
"""Собирает PDF-презентацию (16:9, русский) из результатов и кода проекта."""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).parent
res = json.loads((R / "final_results.json").read_text())
by = {r["name"]: r for r in res}
base = by["baseline_reference"]
best = next(r for r in res if r["name"].endswith("FINAL"))
N = 100000

_ts = R / "timing_stats.json"
tstats = json.loads(_ts.read_text()) if _ts.exists() else {}
_meta = tstats.get("_meta", {})


def med(name, fallback):
    return tstats.get(name, {}).get("median_total_s", fallback)


def rng(name):
    st = tstats.get(name)
    if not st:
        return ""
    return f"{st['min_total_s']:.1f}–{st['max_total_s']:.1f}"


_lstm = next(r for r in res if r["name"].endswith("FINAL"))
e_med = med("E_LSTM_Muon_n80_s32_cosine_FINAL", base["total_s"])
b_med = med("baseline", base["total_s"])
e_over = (e_med / b_med - 1) * 100 if b_med else 0.0
e_gr = _lstm["ratio"] / base["ratio"]
gain = (e_gr - 1) * 100
e_ratio, e_bytes = _lstm["ratio"], _lstm["bytes"]
e_gain = (e_ratio / base["ratio"] - 1) * 100
if tstats:
    _sp = max(v["spread_pct"] for k, v in tstats.items() if not k.startswith("_"))
    _bm = tstats["baseline"]["median_total_s"]
    proto = (f"Время — медиана 3 изолированных прогонов; разброс между прогонами "
             f"до {_sp:.0f} % (хост делится GPU с другим процессом). "
             f"Бейзлайн: медиана {_bm:.1f} с, бюджет +50 % = "
             f"{tstats['_meta']['budget_50pct_s']:.1f} с.")
else:
    proto = ""


def code(path: str, a: int, b: int) -> str:
    return "\n".join((R / path).read_text().splitlines()[a - 1:b])


loop_code = code("codec/core.py", 188, 196)
muon_code = code("codec/optim.py", 20, 26)
run_cmd = ("uv venv --python 3.12 .venv\n"
           "uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128\n"
           "uv pip install --python .venv -r requirements.txt\n"
           "uv run --python .venv python -m codec.cli --config config.json --input data/enwik5")


def table(head, rows):
    cell = ",\n  ".join(", ".join(f"[{c}]" for c in r) for r in [head] + rows)
    return f"#table(columns: {len(head)}, inset: 4pt,\n  {cell},\n)"


base_tbl = table(
    ["Версия", "Исходный, Б", "Сжатый, Б", "Коэфф.", "Суммарно, с"],
    [["Baseline (main.py)", "100 000", "33 276", "3.0052", "27.0"],
     ["*Предложенная: LSTM + Muon*", "100 000", f"*{e_bytes}*", f"*{e_ratio:.4f}*", f"*{e_med:.1f}*"]])

abl_tbl = table(
    ["Вариант", "Байт", "Коэфф.", "Время, с"],
    [["A. LSTM + Adam (референс)", "33 388", "2.9951", "22.1"],
     ["B. LSTM + Adam, окно 32", "33 074", "3.0235", "41.7"],
     ["C. LSTM + Muon, окно 32", "33 386", "2.9953", "8.0"],
     ["D. LSTM + Muon, n=48", "32 153", "3.1101", "49.1"],
     ["*E. LSTM + Muon, n=80, cos (финал)*", f"*{e_bytes}*", f"*{e_ratio:.4f}*", f"*{e_med:.1f}*"],
     ["F. GDN-2 (линейное внимание)", "34 198", "2.9241", "482.8"]])

fig_pareto_90 = ('#figure(image("figs/pareto.png", height: 9.1cm), '
              'caption: "Все прогоны (лог. время) и зум на укладывающиеся в бюджет; '
              'A–F — строки абляционной таблицы")')
fig_curve = 'figure(image("figs/curve.png", width: 100%), caption: "Кривая обучения")'
fig_bars = 'figure(image("figs/bars.png", width: 100%), caption: "Размер после сжатия")'

PREAMBLE = """#set page(width: 25.4cm, height: 14.29cm, margin: (x: 1.6cm, y: 1.3cm))
#set text(font: ("DejaVu Sans"), size: 12.5pt)
#set par(justify: true, leading: 0.78em)
#show heading.where(level: 1): set text(size: 21pt, weight: "bold")
#show table: set text(size: 10pt)
#show heading.where(level: 1): set block(below: 0.7em)

#set page(header: context {
  set text(size: 9pt, fill: gray)
  grid(columns: (1fr, 1fr), align: (left, right),
    [Нейросжатие текста · Федорин К. В., М4145],
    [стр. #counter(page).display()])
})
"""

slides = []

slides.append("""#v(3.2cm)
#align(center)[
#text(size: 29pt, weight: "bold")[Нейросжатие текста онлайн-обучением] \\
#v(0.5em)
#text(size: 17pt)[LSTM + оптимизатор Muon + арифметическое кодирование] \\
#v(1.6em)
#text(size: 15pt)[Лабораторная работа · ИТМО · CT Lab] \\
#v(0.8em)
#text(size: 15pt)[*Студент:* Федорин Кирилл Вячеславович, группа М4145] \\
#text(size: 13pt, fill: gray)[Преподаватель: Е. А. Беляев · eabelyaev\\@itmo.ru]
]""")

slides.append(f"""= Задача
Базовая версия сжимает `enwik5` (100 000 байт) авторегрессионной LSTM с адаптивным
арифметическим кодером. Требуется улучшить коэффициент сжатия при росте времени
не более чем на 50 %.

*Ключевое свойство декодера:* параметры модели не передаются в поток. Декодер
повторяет те же шаги SGD на уже декодированных байтах, поэтому в потоке только
длина файла, маска алфавита и гиперпараметры.

#v(0.5em)
#block(fill: luma(238), inset: 12pt, radius: 5pt)[
*Результат на этом устройстве (RTX 5090):* коэффициент
*{base["ratio"]:.4f} → {e_ratio:.4f}* ({e_gain:+.1f} %), время *{b_med:.1f} → {e_med:.1f} с*.
Файл восстанавливается байт-в-байт (MD5 совпадает), внешних параметров нет.
]""")

slides.append(f"""= Как работает кодек
$
  p(x_1 ... x_N) = product_(t=1)^N p_theta (x_t | x_(<t)), quad
  L = sum_t -log_2 p_theta (x_t | x_(<t)) .
$
Кодек «платит» ровно $-log_2 p$ бит за символ, поэтому оптимизируем именно $L$.

*Три рычага снижения $L$:*
+ *Алфавит из файла* — 256-битная маска, без предположений о типе файла (155 из 256).
+ *Статистическое смешивание* — нейросеть учится медленно; смешиваем её с быстрыми
  order-1..6 и LZP-экспертами геометрической смесью $log p = sum_j a_j log p_j$,
  $a = op("softmax")(u)$ на симплексе.
+ *Быстрая сходимость ядра* — заменяем Adam на *Muon* и удлиняем окно BPTT.

#v(0.2em)
#block(fill: luma(245), inset: 8pt, radius: 4pt, width: 100%)[
#set text(size: 7.5pt)
```python
{loop_code}
```)
]""")

slides.append("""= Главная находка: Adam «висел» на постоянном LR
При воспроизведении базовой версии оказалось, что в нашем цикле *расписание
learning rate не применялось* — LR всё время оставался $5e-3$, тогда как референс
линейно снижает его до $1e-4$. Модель недоучивалась и проигрывала ≈6 % по битам.

После включения $lr(k) = lr_"end" + (lr_"start" - lr_"end")(1 - k slash T)$
кривая обучения *совпала с референсом*:

#v(0.4em)
#table(columns: 3, inset: 4pt,
  [Шаг], [Референс, бит/байт], [Наш кодек],
  [256], [3.3227], [3.3253],
  [512], [2.9107], [2.9137],
  [768], [2.6619], [2.6656],
)

#v(0.4em)
Это дало *честную точку отсчёта*: референс $3.0052$, наш кодек $2.9951$ на том же
устройстве — дальше все улучшения накладываются на корректный цикл.""")

slides.append(f"""= Улучшение: оптимизатор Muon
Для рекуррентных матриц $W$ Muon хранит буфер импульса $B_t$ и применяет
*ортогонализованное* обновление (Ньютон–Шульц, 5 итераций):
$
  B_t = mu B_(t-1) + (1-mu) nabla_W L, quad
  W <- W - eta sqrt(max(m,n)/min(m,n)) thin U_t .
$
Adam масштабирует *поэлементно*, из-за чего несколько крупных весов подавляют
остальные; ортогонализация выравнивает все сингулярные направления.

#block(fill: luma(245), inset: 8pt, radius: 4pt)[
#set text(size: 7.5pt)
```python
{muon_code}
```)
]
*Законность.* Декодер повторяет те же 5 итераций Ньютона–Шульца и буфер импульса
на декодированных байтах детерминированно, поэтому поток остаётся без потерь.
*Измерено:* Muon даёт *2.575* бит/байт против *2.643* у Adam при той же геометрии.""")

slides.append(f"""= Сравнение архитектур и абляций
Все строки — полный цикл кодирование + декодирование со сверкой MD5.

#v(0.3em)
{abl_tbl}

#v(0.3em)
*Вывод:* Muon ускоряет сходимость ядра; меньше потоков (n=80) даёт больше шагов
обучения на байт; GDN-2 (линейное внимание) работает, но в ≈18 раз медленнее и здесь
не окупается.""")

slides.append(f"""= Результаты
{base_tbl}

#v(0.5em)
Формат потока `NSCC1`: 5 байт длины + 32 байта маски алфавита + 12×4 байта
гиперпараметров + 16 байт имени архитектуры + арифметически закодированные данные.

Все параметры, зависящие от файла, лежат в заголовке → тип файла знать не нужно.

{proto}""")

slides.append(f"""= Коэффициент против времени
{fig_pareto_90}""")

slides.append(f"""= Сходимость и размер файла
#grid(columns: (1fr, 1fr), gutter: 1.4em,
  {fig_curve},
  {fig_bars},
)""")

slides.append("""= Линейное внимание и «векторы-эталоны»
Пробовали заменить LSTM на *gated linear attention* с матричной памятью
$S_t in RR^(d_v times d_k)$: каждый столбец — вектор-эталон, а считывание
$S_t^T q_t$ — запрос-реконструкция:
$
  S_t = a_t S_(t-1) + k_t v_t^T, quad a_t = sigma(-"gate"(e_t)) in (0,1).
$
Вариант GDN-2 добавляет *стирание* (правило дельты), позволяя перезаписать
направление за один шаг:
$
  S_t = (I - beta_t k_t k_t^T) a_t S_(t-1) + beta_t v_t k_t^T .
$
Метрика: GDN-2 дал $2.924$ против $3.117$ у LSTM+Muon при времени $483$ с —
архитектура интересна, но на 100 КБ не окупается. Лучший онлайн-результат —
*LSTM+Muon*; абсолютный — итоговое решение (следующий слайд).""")

slides.append(f"""= Итог и цена

#set text(size: 11pt)
#table(
  columns: (1.6fr, 1fr, 1fr, 1fr, 1fr),
  inset: 3pt,
  [*Метод*], [*Байт*], [*Коэфф.*], [*Время, с*], [*Внешние параметры*],
  [Базовый (main.py, RTX 5090)], [33 276], [{base["ratio"]:.4f}], [{b_med:.1f}], [—],
  [*LSTM + Muon (итог)*], [*{e_bytes}*], [*{e_ratio:.4f}*], [*{e_med:.1f}*], [*нет*],
  [Цель +10 %], [30 251], [3.306], [≤ {b_med * 1.5:.1f}], [—],
)

*Коэффициент:* {e_gain:+.1f} % к бейзлайну — цель +10 % не достигнута.
*Время:* {e_med:.1f} с против бюджета {b_med * 1.5:.1f} с ({e_over:+.1f} %) —
лимит +50 % тоже не выполнен.

#block(fill: luma(238), inset: 10pt, radius: 5pt)[
#set text(size: 11pt)
Почему: код платит за обучение «с нуля» на самом файле. Измеренный regret
(разница между онлайн-кодом и кодом теми же финальными весами без обновлений)
= *10 488 байт* из 31 978: онлайн 2.556 бит/байт против 1.718 у финальных весов.
Регрет устойчив — 10.3-10.6 КБ при любых lr (5e-3...1.2e-2) и числе потоков (48...96),
то есть это не настройка, а свойство онлайн-обучения на 100 КБ. Чтобы выйти на
цель +10 %, нужно срезать 16.5 % регрета.
]""")

slides.append(f"""= Воспроизведение
Исходный код проекта: https://github.com/Kiraprint/lstmcompressor_rsi

Окружение создаётся через `uv venv` (сборка torch под CUDA):

#block(fill: luma(245), inset: 10pt, radius: 4pt)[
#set text(size: 7.5pt)
```bash
{run_cmd}
```
]
Итоговая конфигурация: `arch=lstm, n_streams=80, seq_len=32, hidden=768, emb=150,
optimizer=muon, muon_lr_scale=4.0, sched=cosine`.

Ноутбук `notebook.py` (marimo) — формулы, код, абляции и графики.""")

slides.append(f"""#v(2.2cm)
#align(center)[
#text(size: 24pt, weight: "bold")[Спасибо за внимание] \\
#v(0.8em)
#text(size: 14pt)[*LSTM + Muon: {e_ratio:.4f}* ({e_gain:+.1f} % к бейзлайну), {e_med:.1f} с. \\
Восстановление байт-в-байт (MD5), внешних параметров нет. \\
Цель +10 % не достигнута; измеренный regret обучения — 10 488 байт.] \\
#v(1.2em)
#text(size: 13pt, fill: gray)[Федорин Кирилл Вячеславович · М4145 · eabelyaev\\@itmo.ru]
]""")

doc = PREAMBLE + "\n\n#pagebreak()\n".join(slides) + "\n"
(R / "slides.typ").write_text(doc, encoding="utf-8")
print("slides.typ", len(doc), "bytes,", len(slides), "slides")
