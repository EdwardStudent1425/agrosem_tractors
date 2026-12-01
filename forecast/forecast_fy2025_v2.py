"""Прогноз попиту групи B (трактори) на FY2025 (листопад 2024 – жовтень 2025), версія 2.

Що змінено проти forecast_fy2025.py (за результатами переаналізу 29.11.2026, reanalysis/README.md, розділ 5):
  1. Прогноз у двох мірах: штуки та вартість (штуки × поточний прайс; відносна вага, не виручка).
  2. Сезонний профіль і ріст беремо зі сталої когорти (8 295 SKU, усі 36 місяців), бо в повному ряді
     покриття зросло з 62% до 100% і ріст включає наповнення каталогу. Рівень беремо з повного ряду FY2024.
  3. Знизу вгору за ціновими діапазонами: ріст різний для дешевих і дорогих деталей, профіль груповий
     (розділ 7 сезонності: окремі профілі класів змінюють COEFF у середньому на 0,037).
  4. Розбивка прогнозу за сімействами Critical Code для частин 2–3.
  5. Чутливість до FY2022 (воєнний рік) у сезонному індексі.
Старий скрипт forecast_fy2025.py і forecast/out/ не змінюються і є базою для порівняння.

Вхід: reanalysis/out/monthly_by_segment.csv
Вихід: forecast/out_v2/
Запуск з кореня репозиторію:  python forecast/forecast_fy2025_v2.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
SEG = ROOT / "reanalysis" / "out" / "monthly_by_segment.csv"
OUT = Path(__file__).resolve().parent / "out_v2"
OUT.mkdir(parents=True, exist_ok=True)

MONTH_UA = {11: "листопад", 12: "грудень", 1: "січень", 2: "лютий", 3: "березень", 4: "квітень",
            5: "травень", 6: "червень", 7: "липень", 8: "серпень", 9: "вересень", 10: "жовтень"}
MEASURES = {"units": "штуки", "value": "вартість"}
MEASURE_LABEL = {"units": "шт.", "value": "у.о. (за поточним прайсом)"}

# ---------------------------------------------------------------- дані
raw = pd.read_csv(SEG, encoding="utf-8-sig")
MONTH_COLS = [c for c in raw.columns if c[:2] == "20"]
assert len(MONTH_COLS) == 36 and MONTH_COLS[0] == "2021-11" and MONTH_COLS[-1] == "2024-10"
IDX = pd.PeriodIndex(MONTH_COLS, freq="M")


def series(dimension: str, segment: str | None, base: str, measure: str) -> pd.Series:
    q = raw[(raw.dimension == dimension) & (raw.base == base) & (raw.measure == MEASURES[measure])]
    if segment is not None:
        q = q[q.segment == segment]
    assert len(q) == 1, (dimension, segment, base, measure, len(q))
    return pd.Series(q.iloc[0][MONTH_COLS].astype(float).values, index=IDX)


def segments(dimension: str) -> list[str]:
    return list(raw[(raw.dimension == dimension) & (raw.base == "all")].segment.unique())


def check_partition(dimension: str, measure: str, base: str) -> None:
    """Сегменти виміру в сумі дають групу (інакше знизу-вгору прогноз несумісний із групою)."""
    tot = series("all", None, base, measure)
    s = sum(series(dimension, g, base, measure) for g in segments(dimension))
    assert np.allclose(s.values, tot.values, rtol=1e-6), (dimension, measure, base)


for _m in MEASURES:
    for _b in ("all", "cohort"):
        for _d in ("price_band", "cc_family"):
            check_partition(_d, _m, _b)

# ---------------------------------------------------------------- допоміжне


def seasonal_index(hist: pd.Series) -> pd.Series:
    """Відношення до центрованого 12-місячного ковзного середнього, середнє по місяцях, норма до 1."""
    cma = hist.rolling(12, center=True).mean().rolling(2).mean().shift(-1)
    ratio = (hist / cma).dropna()
    si = ratio.groupby(ratio.index.month).mean().reindex(range(1, 13))
    return si / si.mean()


def yoy_growth(hist: pd.Series) -> float:
    return hist.iloc[-12:].sum() / hist.iloc[-24:-12].sum()


def trend_fc(level, si, growth, last, fut, damp=1.0):
    gm = (1 + (growth - 1) * damp) ** (1 / 12)
    return np.array([level * gm ** ((p - last).n + 5.5) * si[p.month] for p in fut])


def hw_fc(hist: pd.Series, fut):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    model = ExponentialSmoothing(hist.values, trend="add", damped_trend=True, seasonal="mul",
                                 seasonal_periods=12, initialization_method="estimated").fit(optimized=True)
    h = (fut[-1] - hist.index[-1]).n
    fc = model.forecast(h)
    return np.array([fc[(p - hist.index[-1]).n - 1] for p in fut])


# Кожен метод: f(all_hist, coh_hist, fut) -> np.array. all_hist — повний ряд, coh_hist — стала когорта.
def M1(a, c, fut): return np.array([a[p - 12] for p in fut])
def M2(a, c, fut): return M1(a, c, fut) * yoy_growth(a)
def M3(a, c, fut): return trend_fc(a.iloc[-12:].mean(), seasonal_index(a), 1.0, a.index[-1], fut)
def M4(a, c, fut): return trend_fc(a.iloc[-12:].mean(), seasonal_index(a), yoy_growth(a), a.index[-1], fut)
def M5(a, c, fut): return trend_fc(a.iloc[-12:].mean(), seasonal_index(a), yoy_growth(a), a.index[-1], fut, 0.5)
def M6(a, c, fut): return hw_fc(a, fut)


def cohort_fc(a, c, fut, damp, si=None):
    """Рівень з повного ряду, профіль і ріст зі сталої когорти."""
    si = seasonal_index(c) if si is None else si
    return trend_fc(a.iloc[-12:].mean(), si, yoy_growth(c), a.index[-1], fut, damp)


def C3(a, c, fut): return cohort_fc(a, c, fut, 0.0)
def C4(a, c, fut): return cohort_fc(a, c, fut, 1.0)
def C5(a, c, fut): return cohort_fc(a, c, fut, 0.5)


def C6(a, c, fut):
    ratio = a.iloc[-12:].sum() / c.iloc[-12:].sum()
    return hw_fc(c, fut) * ratio


METHODS = {
    "M1 той самий місяць торік": M1,
    "M2 торік × ріст": M2,
    "M3 індекс × рівень, без росту": M3,
    "M4 індекс × рівень × повний ріст": M4,
    "M5 індекс × рівень × ½ росту": M5,
    "M6 Holt-Winters": M6,
    "C3 когорта: без росту": C3,
    "C4 когорта: повний ріст": C4,
    "C5 когорта: ½ росту": C5,
    "C6 когорта: Holt-Winters": C6,
}
BASE = ["C5 когорта: ½ росту", "C6 когорта: Holt-Winters"]
LOW, HIGH = "C3 когорта: без росту", "C4 когорта: повний ріст"


def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = pred - actual
    return {"MAE": float(np.mean(np.abs(err))),
            "WAPE_%": float(np.sum(np.abs(err)) / np.sum(actual) * 100),
            "Bias_%": float(np.sum(err) / np.sum(actual) * 100),
            "Річна_похибка_%": float((pred.sum() - actual.sum()) / actual.sum() * 100)}


fut = list(pd.period_range("2024-11", "2025-10", freq="M"))
summary: dict = {"припущення": {
    "вартість": "штуки × поточний прайс (валюта й тип ціни невідомі), відносна вага, не виручка",
    "рівень": "середній місяць FY2024 за повним рядом",
    "профіль_і_ріст": "стала когорта 8 295 SKU",
    "базовий_прогноз": "середнє C5 і C6, як у v1 (там M5 і M6)"}}
fc_tables, bt_tables = {}, {}

for meas in MEASURES:
    a = series("all", None, "all", meas)
    c = series("all", None, "cohort", meas)
    ser = {}
    # ---- бектест A: навчання FY2022–FY2023, прогноз усього FY2024
    a_tr, c_tr, a_te = a.iloc[:24], c.iloc[:24], a.iloc[24:]
    rows_a, pred_a = [], {}
    for name, f in METHODS.items():
        p = f(a_tr, c_tr, list(a_te.index)); pred_a[name] = p
        rows_a.append({"метод": name, **metrics(a_te.values, p)})
    rows_a.append({"метод": "Базовий: середнє C5 і C6", **metrics(a_te.values, (pred_a[BASE[0]] + pred_a[BASE[1]]) / 2)})
    bt_a = pd.DataFrame(rows_a)
    # ---- бектест B: ковзні зрізи в FY2024, горизонти 1 і 3
    rows_b, resid = [], []
    for h in (1, 3):
        for name, f in METHODS.items():
            acts, prs = [], []
            for origin in range(24, 36 - h + 1):
                ah, ch = a.iloc[:origin], c.iloc[:origin]
                tgt = a.index[origin + h - 1]
                p = f(ah, ch, [tgt])[0]
                acts.append(a[tgt]); prs.append(p)
                resid.append({"метод": name, "горизонт": h, "лог": np.log(a[tgt] / p)})
            rows_b.append({"метод": name, "горизонт_міс": h, **{k: v for k, v in metrics(acts, prs).items() if k != "Річна_похибка_%"}})
    bt_b = pd.DataFrame(rows_b); resid = pd.DataFrame(resid)
    bt_tables[meas] = (bt_a, bt_b)
    bt_a.round(2).to_csv(OUT / f"backtest_A_{meas}.csv", sep=";", index=False, encoding="utf-8-sig", decimal=",")
    bt_b.round(2).to_csv(OUT / f"backtest_B_{meas}.csv", sep=";", index=False, encoding="utf-8-sig", decimal=",")

    # ---- інтервали: σ логарифмічних похибок базових методів (бектест A + B з горизонтом 3)
    la = []
    for name in BASE:
        la += list(np.log(a_te.values / pred_a[name]))
    la += list(resid[(resid["метод"].isin(BASE)) & (resid["горизонт"] == 3)]["лог"])
    sigma = float(np.std(la, ddof=1))

    # ---- фінальний прогноз
    allf = pd.DataFrame({"month": [str(p) for p in fut]})
    for name, f in METHODS.items():
        allf[name] = f(a, c, fut)
    fc = pd.DataFrame({"month": allf["month"], "місяць": [MONTH_UA[p.month] for p in fut],
                       "сезонний_індекс": [seasonal_index(c)[p.month] for p in fut],
                       "без_росту": allf[LOW], "базовий": allf[BASE].mean(axis=1), "повний_ріст": allf[HIGH]})
    for lvl, z in (("80", 1.2816), ("95", 1.96)):
        fc[f"нижня_{lvl}%"] = fc["базовий"] * np.exp(-z * sigma)
        fc[f"верхня_{lvl}%"] = fc["базовий"] * np.exp(z * sigma)
    fc_tables[meas] = (fc, sigma, allf, pred_a)

    # ---- чутливість до FY2022: сезонний індекс з усіх 36 і лише з FY2023–FY2024
    si_all, si_2yr = seasonal_index(c), seasonal_index(c.iloc[12:])
    f_all = cohort_fc(a, c, fut, 0.5, si_all); f_2yr = cohort_fc(a, c, fut, 0.5, si_2yr)
    sens = pd.DataFrame({"місяць": [MONTH_UA[p.month] for p in fut],
                         "індекс_36міс": [si_all[p.month] for p in fut],
                         "індекс_FY23_FY24": [si_2yr[p.month] for p in fut],
                         "C5_36міс": f_all, "C5_FY23_FY24": f_2yr})
    sens["різниця_%"] = (sens["C5_FY23_FY24"] / sens["C5_36міс"] - 1) * 100
    sens.round(3).to_csv(OUT / f"sensitivity_FY2022_{meas}.csv", sep=";", index=False, encoding="utf-8-sig", decimal=",")
    summary[f"{meas}_чутливість_FY2022"] = {"річна_різниця_%": round(float(f_2yr.sum() / f_all.sum() * 100 - 100), 2),
                                           "лютий_різниця_%": round(float(sens.loc[3, "різниця_%"]), 1),
                                           "березень_різниця_%": round(float(sens.loc[4, "різниця_%"]), 1)}

# ---------------------------------------------------------------- знизу вгору за ціновими діапазонами і сімействами CC


def bottom_up(dimension: str, meas: str, a_all: pd.Series, c_all: pd.Series, upto: int | None = None, fut_idx=None):
    """Σ по сегментах: рівень сегмента × груповий профіль (когорта) × ½ росту сегмента (когорта).
    upto: навчальна довжина (для бектесту), fut_idx: періоди прогнозу."""
    n = len(a_all) if upto is None else upto
    fut_idx = fut if fut_idx is None else fut_idx
    c_grp = c_all.iloc[:n]
    si = seasonal_index(c_grp)
    parts = {}
    for g in segments(dimension):
        ag = series(dimension, g, "all", meas).iloc[:n]
        cg = series(dimension, g, "cohort", meas).iloc[:n]
        parts[g] = trend_fc(ag.iloc[-12:].mean(), si, yoy_growth(cg), ag.index[-1], fut_idx, 0.5)
    return parts


bu_rows = []
for meas in MEASURES:
    a = series("all", None, "all", meas); c = series("all", None, "cohort", meas)
    a_te = a.iloc[24:]
    td = C5(a.iloc[:24], c.iloc[:24], list(a_te.index))
    row = {"міра": meas, "метод": "зверху вниз C5", **metrics(a_te.values, td)}
    bu_rows.append(row)
    for dim in ("price_band", "cc_family"):
        parts = bottom_up(dim, meas, a, c, upto=24, fut_idx=list(a_te.index))
        bu = sum(parts.values())
        bu_rows.append({"міра": meas, "метод": f"знизу вгору: {dim}", **metrics(a_te.values, bu)})
bu_df = pd.DataFrame(bu_rows)
bu_df.round(2).to_csv(OUT / "backtest_A_bottom_up_vs_top_down.csv", sep=";", index=False, encoding="utf-8-sig", decimal=",")

# ---------------------------------------------------------------- розбивка для частин 2–3 (за сімействами CC та ціновими діапазонами)
break_rows = []
for meas in MEASURES:
    a = series("all", None, "all", meas); c = series("all", None, "cohort", meas)
    fc = fc_tables[meas][0]
    for dim in ("price_band", "cc_family"):
        parts = bottom_up(dim, meas, a, c)
        tot = sum(parts.values())
        for g, v in parts.items():
            alloc = fc["базовий"].values * v / tot            # узгоджуємо з груповим базовим прогнозом
            hist12 = series(dim, g, "all", meas).iloc[-12:].sum()
            break_rows.append({"міра": meas, "виміp": dim, "сегмент": g, "FY2024_факт": hist12,
                               "FY2025_базовий": alloc.sum(), "ріст_%": (alloc.sum() / hist12 - 1) * 100,
                               "частка_FY2025_%": alloc.sum() / fc["базовий"].sum() * 100,
                               **{f"{MONTH_UA[p.month]}": x for p, x in zip(fut, alloc)}})
brk = pd.DataFrame(break_rows)
brk.round(1).to_csv(OUT / "forecast_by_segment_FY2025.csv", sep=";", index=False, encoding="utf-8-sig", decimal=",")

# ---------------------------------------------------------------- збереження
for meas, (fc, sigma, allf, pred_a) in fc_tables.items():
    out = fc.copy()
    for col in out.columns[3:]:
        out[col] = out[col].round(0).astype(int)
    out["сезонний_індекс"] = fc["сезонний_індекс"].round(3)
    out.to_csv(OUT / f"forecast_group_FY2025_{meas}.csv", sep=";", index=False, encoding="utf-8-sig", decimal=",")
    allf.round(0).to_csv(OUT / f"forecast_all_methods_{meas}.csv", sep=";", index=False, encoding="utf-8-sig", decimal=",")
    a = series("all", None, "all", meas); c = series("all", None, "cohort", meas)
    summary[meas] = {
        "FY2022": float(a.iloc[:12].sum()), "FY2023": float(a.iloc[12:24].sum()), "FY2024": float(a.iloc[24:].sum()),
        "ріст_FY2023_%_повний_ряд": round((a.iloc[12:24].sum() / a.iloc[:12].sum() - 1) * 100, 1),
        "ріст_FY2024_%_повний_ряд": round((a.iloc[24:].sum() / a.iloc[12:24].sum() - 1) * 100, 1),
        "ріст_FY2023_%_когорта": round((c.iloc[12:24].sum() / c.iloc[:12].sum() - 1) * 100, 1),
        "ріст_FY2024_%_когорта": round((c.iloc[24:].sum() / c.iloc[12:24].sum() - 1) * 100, 1),
        "FY2025_без_росту": float(fc["без_росту"].sum()), "FY2025_базовий": float(fc["базовий"].sum()),
        "FY2025_повний_ріст": float(fc["повний_ріст"].sum()),
        "базовий_до_FY2024_%": round((fc["базовий"].sum() / a.iloc[24:].sum() - 1) * 100, 1),
        "sigma_лог_похибки": round(sigma, 4), "похибка_місяця_%": round((np.exp(sigma) - 1) * 100, 1),
        "лют_бер_частка_%": round(float(fc.loc[3:4, "базовий"].sum() / fc["базовий"].sum() * 100), 1),
        "річні_суми_усіх_методів": {k: round(float(v.sum())) for k, v in allf.drop(columns="month").items()},
    }
(OUT / "summary_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- графік (дві панелі, як сезонність-по-роках.png)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
for ax, meas in zip(axes, MEASURES):
    fc, sigma, allf, pred_a = fc_tables[meas]
    a = series("all", None, "all", meas)
    xh = [p.to_timestamp() for p in a.index]; xf = [p.to_timestamp() for p in fut]
    sc = 1.0 if meas == "units" else 1e-3
    ax.plot(xh, a.values * sc, color="#1f5fa8", lw=2, label="Факт")
    ax.fill_between(xf, fc["нижня_80%"] * sc, fc["верхня_80%"] * sc, color="#e07b1f", alpha=0.18, label="80% інтервал")
    ax.plot(xf, fc["базовий"] * sc, color="#e07b1f", lw=2.2, marker="o", ms=4, label="Базовий FY2025")
    ax.plot(xf, fc["повний_ріст"] * sc, color="#e07b1f", lw=1, ls="--", label="Повний ріст")
    ax.plot(xf, fc["без_росту"] * sc, color="#8a8a8a", lw=1, ls="--", label="Без росту")
    bt = (pred_a[BASE[0]] + pred_a[BASE[1]]) / 2
    ax.plot(xh[24:], bt * sc, color="#2a9d5c", lw=1.3, ls=":", label="Перевірка: FY2024 з даних до жовт. 2023")
    for fy in (2022, 2023, 2024, 2025):
        ax.axvspan(pd.Timestamp(f"{fy}-02-01"), pd.Timestamp(f"{fy}-03-31"), color="#f2c94c", alpha=0.15, lw=0)
    ax.axvline(pd.Timestamp("2024-11-01"), color="black", lw=0.8)
    ax.set_title("У штуках" if meas == "units" else "У вартості (тис. у.о., за поточним прайсом)")
    ax.set_ylabel("шт. за місяць" if meas == "units" else "тис. у.о. за місяць")
    ax.grid(alpha=0.25)
axes[0].legend(loc="upper left", fontsize=8.5)
fig.suptitle("Група B (трактори): продажі по місяцях і прогноз на FY2025", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "forecast_FY2025_v2.png", dpi=150)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
for meas in MEASURES:
    bt_a, bt_b = bt_tables[meas]
    print(f"\n=== {meas}: бектест A ==="); print(bt_a.round(2).to_string())
    print(f"--- {meas}: бектест B ---"); print(bt_b.round(2).to_string())
    print(f"--- {meas}: прогноз ---"); print(fc_tables[meas][0].round(0).to_string())
print("\n=== зверху вниз vs знизу вгору (бектест A) ==="); print(bu_df.round(2).to_string())
print("\n=== розбивка ==="); print(brk[["міра", "виміp", "сегмент", "FY2024_факт", "FY2025_базовий", "ріст_%", "частка_FY2025_%"]].round(1).to_string())
print(json.dumps(summary, ensure_ascii=False, indent=1))
