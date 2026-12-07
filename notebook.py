import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # Нейросжатие текста: LSTM + байесовское переключение n-грамм

        Онлайн-кодек из задания: байтовый LSTM предсказывает следующий символ,
        арифметический кодер платит за него $-\log_2 p$ бит, после чего делается
        один шаг SGD. Декодер повторяет ту же траекторию обучения по уже
        декодированным байтам, поэтому веса в поток не передаются.

        Улучшение — *байесовское переключение экспертов*: рядом с сетью стоят
        байтовые n-граммы, и распределения смешиваются линейно
        $p=\sum_e w_e p_e$ с весами, обновляемыми апостериором Байеса.
        """
    )
    return


@app.cell
def _():
    import json

    import matplotlib.pyplot as plt
    import numpy as np

    from codec import Config, decode_frame, encode_frame, run

    return Config, decode_frame, encode_frame, json, np, plt, run


@app.cell
def _(Config):
    cfg = Config.load("config.json")
    cfg
    return (cfg,)


@app.cell
def _(cfg, decode_frame, encode_frame, np, run):
    raw = open("data/enwik5", "rb").read()

    r = run(raw, cfg, compress=True)
    frame = encode_frame(r["payload"], len(raw), r["alphabet"], cfg)
    head, payload = decode_frame(frame)
    back = run(payload, cfg, compress=False, alphabet=head["alphabet"],
               length=head["len"])

    result = {
        "исходный, Б": len(raw),
        "сжатый, Б": len(frame),
        "коэффициент": round(len(raw) / len(frame), 4),
        "бит/байт": round(r["bpb"], 4),
        "байт-в-байт": back["data"] == raw,
    }
    curve = np.array(r["curve"], dtype=float)
    result
    return curve, result


@app.cell
def _(mo, result):
    rows = "\n".join(f"| {k} | {v} |" for k, v in result.items())
    mo.md(
        f"""
        ## Результат на `data/enwik5`

        | метрика | значение |
        |---|---|
        {rows}

        Для сравнения: базовый кодек из задания даёт на этом файле
        33 276 байт, коэффициент 3.0052.
        """
    )
    return


@app.cell
def _(curve, mo, plt):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(curve[:, 0], curve[:, 1], lw=1.8, color="#1f6f9f")
    ax.set_xlabel("шаг кодирования")
    ax.set_ylabel("бит/байт (накопленное среднее)")
    ax.grid(alpha=0.3)
    ax.set_title("Сходимость онлайн-модели на enwik5")
    fig
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Почему это работает

        Кодер платит ровно $L=\sum_t -\log_2 p(x_t\mid x_{<t})$ — то же, что
        оптимизирует обучение. Сеть стартует случайной, поэтому первые сотни
        шагов предсказывает почти наугад, тогда как таблицы n-грамм полезны
        с первых байт.

        Веса экспертов:

        $$w_e \leftarrow (1-\alpha)\,\frac{w_e\,p_e(s)}{p(s)} + \frac{\alpha}{E}$$

        где $p(s)=\sum_e w_e p_e(s)$ — вероятность наблюдённого символа под
        смесью, $E=8$ — число экспертов (сеть + n-граммы порядков 1, 2, 3, 4, 5,
        6, 8). Примесь $\alpha$ убывает линейно от 0.95 до 0.02: в начале система
        доверяет данным, к концу — эксплуатация найденного.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Запуск

        ```bash
        bash run.sh
        ```

        Создаёт окружение, кодирует `data/enwik5`, распаковывает и сверяет MD5.
        Без CUDA кодек работает на CPU, примерно в 20 раз медленнее.
        """
    )
    return


if __name__ == "__main__":
    app.run()
