"""Переаналіз групи B (Трактори) у розрізі типу деталі.

Відповідь на зауваження після проміжної презентації: попередній аналіз
сумував штуки всіх деталей разом (болт = трансмісія). Тут кожен висновок
рахується окремо за:
  * функціональною системою трактора (рівень 1 без назви серії),
  * сімейством Critical Code (додаток 3 кейсу),
  * ціновим діапазоном,
і завжди у двох мірах: штуки та вартість за прайсом (штуки × Прайс).

Запуск з кореня репозиторію:
    python reanalysis/segment_analysis.py                  # лише група B → reanalysis/out/
    python reanalysis/segment_analysis.py --with-engines   # B + «Двигуни» + фільтри й паси для тракторів → reanalysis/out_with_engines/

Двигуни в файлі — окрема група 3-го рівня, спільна для тракторів і комбайнів.
Розділити їх за даними файлу не можна (див. engine_prefix_tag): основні деталі
двигуна однакові для обох машин. Дані комбайнів у розрахунках не використовуються.
Виключаються лише деталі двигуна з «комбайновим» префіксом номера John Deere
(H/AH/Z/AZ — заводи збиральної техніки); решта включається з приміткою.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "out"

SNAPSHOT = pd.Period("2024-11", "M")  # зріз 12.11.2024; листопад неповний
N_MONTHS = 36
FY_MONTHS = ["лис", "гру", "січ", "лют", "бер", "кві", "тра", "чер", "лип", "сер", "вер", "жов"]

# ---------------------------------------------------------------- сегменти
SYSTEMS = [  # (регулярний вираз по рівню 1, назва системи, укрупнений клас)
    (r"^Трансмісії", "Трансмісія", "Силова передача"),
    (r"^Передній міст", "Передній міст", "Силова передача"),
    (r"^Задній міст", "Задній міст", "Силова передача"),
    (r"^Гідросистеми", "Гідросистема", "Гідравліка й паливо"),
    (r"^Паливна система", "Паливна система", "Гідравліка й паливо"),
    (r"^Електросистеми", "Електросистема", "Електрика"),
    (r"^Рульова система", "Рульове й гальма", "Керування й гальма"),
    (r"^Навіска", "Навіска, ВОМ", "Навіска, ВОМ"),
    (r"^Кабіна", "Кабіна й кузов", "Кабіна й кузов"),
    # група «Двигуни» (лише з --with-engines)
    (r"^Головка блоку", "Двигун: головка блоку", "Двигун"),
    (r"^Паливна апаратура", "Двигун: паливна апаратура", "Двигун"),
    (r"^З/Ч двигунів", "Двигун: інші з/ч", "Двигун"),
    # «Фільтри для тракторів» і «Паси для тракторів» лежать у групах 3-го рівня «Фільтри» / «Паси» (лише з --with-engines)
    (r"^Фільтри для тракторів", "Фільтри для тракторів", "Фільтри й паси"),
    (r"^Паси для тракторів", "Паси для тракторів", "Фільтри й паси"),
]
SCOPE_LABEL = "група B"
TRACTOR_CONSUMABLES = ["Фільтри для тракторів", "Паси для тракторів"]  # рівень 1 у групах «Фільтри» / «Паси»

CC_FAMILY = {
    11: "11 ТО й витратні",
    12: "12/13 Простій, <2 год",
    13: "12/13 Простій, <2 год",
    14: "14 Простій, >2 год",
    15: "15 Знос/ремонт",
    20: "20 Капремонт (re-life)",
    21: "21 Метизи",
    50: "5x Повільні",
    51: "5x Повільні",
    52: "5x Повільні",
    54: "5x Повільні",
    55: "5x Повільні",
    90: "9x/99/0 Інше",
    91: "9x/99/0 Інше",
    99: "9x/99/0 Інше",
    0: "9x/99/0 Інше",
}
CC_ORDER = [
    "11 ТО й витратні",
    "12/13 Простій, <2 год",
    "14 Простій, >2 год",
    "15 Знос/ремонт",
    "20 Капремонт (re-life)",
    "21 Метизи",
    "5x Повільні",
    "9x/99/0 Інше",
]
# Повільні коди 5x — це ті самі класи деталей, що й базові (додаток 3).
CC_BASE = {50: 20, 51: 11, 52: 12, 54: 14, 55: 15}

PRICE_BINS = [0, 10, 50, 200, 1000, math.inf]
PRICE_LABELS = ["<10", "10–50", "50–200", "200–1000", ">1000"]


def month_of(k: int) -> pd.Period:
    """k місяців тому відносно зрізу (k=1 — жовтень 2024)."""
    return SNAPSHOT - k


def fy_of(p: pd.Period) -> int:
    return p.year + 1 if p.month >= 11 else p.year


def monthly(frame: pd.DataFrame, cols: list, which: int) -> pd.DataFrame:
    """which=0 — продажі, 1 — хіти; колонки від найстаршого місяця до жовтня 2024."""
    start = cols.index([c for c in cols if str(c).startswith("Продажі\n1 ")][0])
    data = {}
    for k in range(1, N_MONTHS + 1):
        data[month_of(k)] = pd.to_numeric(frame.iloc[:, start + 2 * (k - 1) + which], errors="coerce").values
    return pd.DataFrame({p: data[p] for p in sorted(data)})


# Префікс номера деталі John Deere вказує завод-розробник. Перевірка на мітках
# самого файлу: у групі «Трактори» 97% назв з номером мають R/RE/AL/L,
# у групі «Комбайни» — переважно AH/H/AZ/Z. Номер є лише в частині назв.
JD_CODE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{1,3})(\d{3,7})")
PREFIX_COMBINE = {"H", "AH", "HXE", "Z", "AZ", "ZN"}      # Harvester Works / Zweibrücken
PREFIX_TRACTOR = {"L", "AL", "LVA", "LVU"}                # Mannheim (трактори 6R/6M)
PREFIX_ENGINE = {"R", "RE", "AR", "DZ", "RG", "SE", "T", "AT", "M", "JD"}  # Waterloo / двигуни / загальні


def engine_prefix_tag(names: pd.Series) -> pd.DataFrame:
    """Тег деталі двигуна за префіксом номера John Deere у назві.

    * «комбайнова (префікс H/AH/Z/AZ)» — деталь заводу збиральної техніки → виключаємо;
    * «тракторна (префікс L/AL)» — завод у Мангеймі (трактори);
    * «спільна деталь двигуна (R/RE/DZ…)» — деталь самого двигуна, однакова для
      трактора й комбайна, розділити неможливо;
    * «номера немає» — у назві немає номера, розділити неможливо.
    """
    pref = names.map(lambda x: (JD_CODE.findall(str(x)) or [(None, None)])[0][0])
    tag = np.select(
        [pref.isin(PREFIX_COMBINE), pref.isin(PREFIX_TRACTOR), pref.notna()],
        ["комбайнова (префікс H/AH/Z/AZ)", "тракторна (префікс L/AL)", "спільна деталь двигуна (R/RE/DZ…)"],
        default="номера немає")
    return pd.DataFrame({"jd_prefix": pref.values, "engine_tag": tag})


def load(source: Path, with_engines: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = pd.read_excel(source)
    cols = list(raw.columns)
    groups = {"Трактори", "Двигуни"} if with_engines else {"Трактори"}
    lvl1_extra = set(TRACTOR_CONSUMABLES) if with_engines else set()
    b = raw[raw["Номенклатурна гр 3 рівень"].astype(str).str.strip().isin(groups)
            | raw["Номенклатурна гр 1 рівень"].astype(str).str.strip().isin(lvl1_extra)].copy()
    b = b.reset_index(drop=True)
    is_engine = (b["Номенклатурна гр 3 рівень"].astype(str).str.strip() == "Двигуни").values
    tags = engine_prefix_tag(b["Назва"])
    tags.loc[~is_engine, "engine_tag"] = ""
    dropped = b[(tags["engine_tag"] == "комбайнова (префікс H/AH/Z/AZ)").values]
    keep = (tags["engine_tag"] != "комбайнова (префікс H/AH/Z/AZ)").values
    b, tags, is_engine = b[keep].reset_index(drop=True), tags[keep].reset_index(drop=True), is_engine[keep]

    attr = pd.DataFrame(
        {
            "sku": b["Артикул"],
            "name": b["Назва"].astype(str).str.strip(),
            "lvl1": b["Номенклатурна гр 1 рівень"].astype(str).str.strip(),
            "series": b["Номенклатурна гр 2 рівень"].astype(str).str.strip().replace({"Трактрори 6B": "Трактори 6B"}),
            "price": b["Прайс"].astype(float),
            "ret": b["Індикотор повернення"].astype(str).str.strip().map({"Retun": "R (можна повернути)", "NO": "E (не можна)"}),
            "cc": b["Critical Code"].astype(int),
            "icc": b["Inventory Class Code"].astype(str).str.strip(),
            "stock": b["Доступний залишок на складі"].astype(float),
            "ordered": b["В замовленні постачальника"].astype(float),
            "reserve": b["Зарезервовано на складі"].astype(float),
            "pack": b["К-сть в упаковці"],
        }
    )
    sysname, sysclass = [], []
    for v in attr["lvl1"]:
        for pat, nm, cl in SYSTEMS:
            if re.search(pat, v):
                sysname.append(nm)
                sysclass.append(cl)
                break
        else:
            raise ValueError(f"Невідома система: {v}")
    attr["system"] = sysname
    attr["sys_class"] = sysclass
    attr["cc_family"] = attr["cc"].map(CC_FAMILY)
    attr["cc_base"] = attr["cc"].map(lambda c: CC_BASE.get(c, c))
    attr["price_band"] = pd.cut(attr["price"], PRICE_BINS, labels=PRICE_LABELS, right=False).astype(str)

    attr["is_engine"] = is_engine
    attr["jd_prefix"] = tags["jd_prefix"].values
    attr["engine_tag"] = tags["engine_tag"].values
    attr.attrs["engine_dropped"] = [
        {"name": str(n).strip(), "lvl2": str(l2).strip()}
        for n, l2 in zip(dropped["Назва"], dropped["Номенклатурна гр 2 рівень"])]

    # NaN = невідомо (позиції ще не було в обліку)
    S = monthly(b, cols, 0)
    H = monthly(b, cols, 1)
    return attr, S, H


# ---------------------------------------------------------------- метрики
def fy_cols(S: pd.DataFrame, fy: int) -> list:
    return [p for p in S.columns if fy_of(p) == fy]


def segment_table(attr, S, H, key: str) -> pd.DataFrame:
    f22, f23, f24 = (fy_cols(S, y) for y in (2022, 2023, 2024))
    d = attr.copy()
    d["u22"] = S[f22].sum(axis=1, min_count=1).fillna(0)
    d["u23"] = S[f23].sum(axis=1, min_count=1).fillna(0)
    d["u24"] = S[f24].sum(axis=1, min_count=1).fillna(0)
    d["h24"] = H[f24].sum(axis=1, min_count=1).fillna(0)
    for y in ("22", "23", "24"):
        d[f"v{y}"] = d[f"u{y}"] * d["price"]
    d["stock_v"] = d["stock"] * d["price"]
    d["ordered_v"] = d["ordered"] * d["price"]
    d["sold24_flag"] = d["u24"] > 0
    g = d.groupby(key, observed=True)
    t = pd.DataFrame(
        {
            "SKU": g.size(),
            "SKU з продажами FY24": g["sold24_flag"].sum(),
            "Штуки FY24": g["u24"].sum(),
            "Вартість FY24": g["v24"].sum(),
            "Хіти FY24": g["h24"].sum(),
            "Штуки FY22": g["u22"].sum(),
            "Вартість FY22": g["v22"].sum(),
            "Залишок, вартість": g["stock_v"].sum(),
            "Замовлено, вартість": g["ordered_v"].sum(),
        }
    )
    t["Частка штук FY24, %"] = 100 * t["Штуки FY24"] / t["Штуки FY24"].sum()
    t["Частка вартості FY24, %"] = 100 * t["Вартість FY24"] / t["Вартість FY24"].sum()
    t["Середня ціна проданої од."] = t["Вартість FY24"] / t["Штуки FY24"]
    t["Штук на хіт"] = t["Штуки FY24"] / t["Хіти FY24"]
    t["Ріст вартості FY22→FY24, %"] = 100 * (t["Вартість FY24"] / t["Вартість FY22"] - 1)
    t["Ріст штук FY22→FY24, %"] = 100 * (t["Штуки FY24"] / t["Штуки FY22"] - 1)
    t["Оборотність (знімок)"] = t["Вартість FY24"] / t["Залишок, вартість"]
    t["Покриття залишком, міс."] = 12 * t["Залишок, вартість"] / t["Вартість FY24"]
    return t


def seasonal_indices(S: pd.DataFrame, price: pd.Series | None, mask: pd.Series) -> pd.DataFrame:
    """Індекс місяця в кожному FY = місяць / середній місяць цього FY.

    Ділення на середнє свого року прибирає ріст між роками; рахуємо на сталій
    когорті (усі 36 місяців відомі), щоб розширення каталогу не спотворювало
    картину. Якщо передано price — рахуємо у вартості.
    """
    X = S[mask]
    if price is not None:
        X = X.mul(price[mask], axis=0)
    m = X.sum(axis=0)
    rows = {}
    for fy in (2022, 2023, 2024):
        ser = m[[p for p in m.index if fy_of(p) == fy]]
        rows[f"FY{fy}"] = (ser / ser.mean()).values
    t = pd.DataFrame(rows, index=FY_MONTHS).T
    t.loc["середнє"] = t.loc[["FY2022", "FY2023", "FY2024"]].mean()
    t.loc["середнє FY23–24"] = t.loc[["FY2023", "FY2024"]].mean()
    return t


def sbc_class(row: np.ndarray) -> tuple[str, float, float, int]:
    """Класифікація Syntetos–Boylan–Croston за відомими місяцями."""
    x = row[~np.isnan(row)]
    nz = x[x > 0]
    if len(x) < 12:
        return "коротка історія", np.nan, np.nan, len(nz)
    if len(nz) == 0:
        return "немає продажів", np.nan, np.nan, 0
    adi = len(x) / len(nz)
    cv2 = (nz.std(ddof=0) / nz.mean()) ** 2 if len(nz) > 1 else 0.0
    if len(nz) < 2:
        cls = "поодинокий (1 продаж)"
    elif adi < 1.32 and cv2 < 0.49:
        cls = "рівний (smooth)"
    elif adi < 1.32:
        cls = "нерівний (erratic)"
    elif cv2 < 0.49:
        cls = "переривчастий (intermittent)"
    else:
        cls = "грудковий (lumpy)"
    return cls, adi, cv2, len(nz)


# ------------------------------------------------- рівень сервісу → COEFF
def z_of(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)


def newsvendor_table() -> pd.DataFrame:
    """Критичний дріб P(D<=Q) = Cu/(Cu+Co) для класів CC, як у лекції Newsvendor.

    Одиниці — частки закупівельної вартості деталі c за один місяць перегляду.
    Co (зайва одиниця лежить ще місяць): ставка утримання h/12 для R;
      для E додаємо ризик неліквіду, бо повернути виробнику не можна.
    Cu (бракує одиниці):
      * клієнт чекає — «реактивна потужність» з лекції: доплата за термінове
        S0 замість S3 (знижка S3 = 14%) → премія ≈ 0,14/(1−0,14) ≈ 16% від c;
      * машина стоїть (CC 12/13/14) — клієнт іде до іншого постачальника,
        втрачаємо маржу: m/(1−m) від c (m — частка маржі в ціні).
    Числа h, m, ризику неліквіду і частки втрачених продажів не дані в кейсі,
    тому подаємо діапазон (низький/базовий/високий), а не одне значення.
    """
    premium = 0.14 / (1 - 0.14)
    scen = {
        "низький Cu / високий Co": dict(h=0.35, m=0.25, obs=0.02, lost=None),
        "базовий": dict(h=0.25, m=0.35, obs=0.01, lost=None),
        "високий Cu / низький Co": dict(h=0.15, m=0.45, obs=0.005, lost=None),
    }
    # частка дефіциту, що стає втраченим продажем (решта — чекає S0)
    lost_share = {
        "11 ТО й витратні": (0.5, 0.7, 0.9),
        "12/13 Простій, <2 год": (0.5, 0.7, 0.9),
        "14 Простій, >2 год": (0.3, 0.5, 0.7),
        "15 Знос/ремонт": (0.2, 0.3, 0.5),
        "20 Капремонт (re-life)": (0.0, 0.1, 0.2),
        "21 Метизи": (0.3, 0.5, 0.7),
    }
    rows = []
    for fam, shares in lost_share.items():
        for (sname, s), ls in zip(scen.items(), shares):
            margin_loss = s["m"] / (1 - s["m"])
            cu = ls * margin_loss + (1 - ls) * premium
            for ret in ("R", "E"):
                co = s["h"] / 12 + (0 if ret == "R" else s["obs"])
                rows.append(
                    dict(cc_family=fam, scenario=sname, ret=ret, h=s["h"], m=s["m"], lost_share=ls,
                         Cu=round(cu, 4), Co=round(co, 4), critical_fractile=round(cu / (cu + co), 3))
                )
    return pd.DataFrame(rows)


def coeff_by_month(attr, S, idx_by_family: dict, service: dict, L: int = 3, R: int = 1,
                   growth: float = 1.0, min_hits: float = 0) -> pd.DataFrame:
    """COEFF для кожного місяця замовлення і класу CC.

    COEFF = (очікуваний попит за L+R місяців + страховий запас) / SOLD (12 міс.).
    Попит SKU за вікно = річний SOLD × частка вікна в сезонному профілі класу × ріст.
    Страховий запас рахуємо на рівні SKU (Пуассон з дисперсією, оціненою з даних:
    σ² = φ·μ), бо попит рідкий; потім зважуємо на SOLD. Так COEFF класу враховує,
    що дрібні рідкі позиції вимагають відносно більшого запасу.
    """
    f24 = fy_cols(S, 2024)
    sold = S[f24].sum(axis=1, min_count=1).fillna(0)
    # дисперсія відносно середнього (φ) за 36 міс. — для кожного SKU
    mu_m = S.mean(axis=1)
    var_m = S.var(axis=1)
    phi = (var_m / mu_m).clip(lower=1.0).fillna(1.0).clip(upper=20)
    rows = []
    for fam in idx_by_family:
        sel = (attr["cc_family"] == fam) & (sold > 0) & (attr["hits24"] >= min_hits)
        if sel.sum() == 0:
            continue
        shares = np.array(idx_by_family[fam]) / 12.0  # частка кожного місяця у році
        p = service[fam]
        z = z_of(p)
        for start in range(12):
            w = [(start + j) % 12 for j in range(L + R)]
            share = shares[w].sum()
            mu = sold[sel] * share * growth
            sigma = np.sqrt(phi[sel] * mu)
            target = mu + z * sigma
            rows.append(dict(cc_family=fam, order_month=FY_MONTHS[start], service=p,
                             window_share=round(share, 3),
                             COEFF=round(target.sum() / sold[sel].sum(), 3),
                             COEFF_no_safety=round(mu.sum() / sold[sel].sum(), 3)))
    return pd.DataFrame(rows)


# ------------------------------------------- перевірка надійності сезонних відмінностей
def robustness(attr, S, cohort, n_boot=600, seed=7):
    """Які сезонні особливості сегментів можна вважати надійними, а які — шумом.

    Для кожного сегмента й місяця рахуємо:
      * індекс за кожен бюджетний рік у вартості й у штуках (стала когорта);
      * частку бутстреп-вибірок SKU (n_boot), де місяць вище середнього в усі три роки;
      * внесок найбільшої SKU й п'яти найбільших SKU у цю клітинку (концентрація).
    «Надійно» = вище середнього в усі три роки в обох мірах, бутстреп >= 90% і одна SKU <= 25%.
    Окремо: індекс лютого з 90% інтервалом проти лютого всієї групи, і «базова лінія» шуму:
    скільки клітинок поза січнем–березнем були б вище середнього в усі три роки випадково
    (місяці всередині кожного року перемішуються).
    """
    rng = np.random.default_rng(seed)
    V = S.mul(attr["price"], axis=0)

    def idx(a):
        a = a.reshape(3, 12)
        return a / a.mean(axis=1, keepdims=True)

    def analyse(mask):
        Xv = V[mask & cohort].to_numpy(dtype=float)
        Xu = S[mask & cohort].to_numpy(dtype=float)
        n = len(Xv)
        iv, iu = idx(Xv.sum(axis=0)), idx(Xu.sum(axis=0))
        hit, feb = np.zeros(12), []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, n, n), minlength=n)
            b = idx(w @ Xv)
            hit += (b > 1).all(axis=0)
            feb.append(b[:, 3].mean())
        c = Xv.reshape(n, 3, 12).sum(axis=1)
        tot = np.where(c.sum(axis=0) > 0, c.sum(axis=0), np.nan)
        return dict(n=n, iv=iv, iu=iu, boot=hit / n_boot, feb=(np.percentile(feb, 5), np.percentile(feb, 95)),
                    top1=c.max(axis=0) / tot, top5=np.sort(c, axis=0)[-5:].sum(axis=0) / tot)

    ref = analyse(pd.Series(True, index=attr.index))
    ref_feb = float(ref["iv"][:, 3].mean())
    ref_lo, ref_hi = float(ref["feb"][0]), float(ref["feb"][1])
    cells, feb_rows, perm_src = [], [], []
    for dim in ("system", "cc_family", "price_band", "series"):
        for g in sorted(attr[dim].unique()):
            if (attr[dim].eq(g) & cohort).sum() < 30:
                continue
            r = analyse(attr[dim].eq(g))
            if dim in ("system", "cc_family") and not str(g).startswith(("Двигун", "Фільтри", "Паси")):
                perm_src.append(r["iv"])
            for j, m in enumerate(FY_MONTHS):
                av, au = bool((r["iv"][:, j] > 1).all()), bool((r["iu"][:, j] > 1).all())
                robust = av and au and r["boot"][j] >= 0.9 and r["top1"][j] <= 0.25
                cells.append(dict(dimension=dim, segment=g, cohort_sku=r["n"], month=m,
                                  **{f"v_FY{2022 + y}": round(float(r["iv"][y, j]), 2) for y in range(3)},
                                  **{f"u_FY{2022 + y}": round(float(r["iu"][y, j]), 2) for y in range(3)},
                                  above_all_years_value=av, above_all_years_units=au,
                                  bootstrap_share=round(float(r["boot"][j]), 2),
                                  top1_sku_share=round(float(r["top1"][j]), 2), top5_sku_share=round(float(r["top5"][j]), 2),
                                  robust=robust))
            fm = float(r["iv"][:, 3].mean())
            # відрізняється від групи, лише якщо 90% інтервали сегмента й групи не перетинаються
            verdict = "сильніший" if r["feb"][0] > ref_hi else "слабший" if r["feb"][1] < ref_lo else "не відрізняється"
            feb_rows.append(dict(dimension=dim, segment=g, cohort_sku=r["n"], feb_index_value=round(fm, 2),
                                 ci90_low=round(float(r["feb"][0]), 2), ci90_high=round(float(r["feb"][1]), 2),
                                 group_feb=round(ref_feb, 2), vs_group=verdict,
                                 top1_sku_share=round(float(r["top1"][3]), 2), top5_sku_share=round(float(r["top5"][3]), 2)))
    nw = [i for i in range(12) if i not in (2, 3, 4)]
    obs = sum(int((iv[:, nw] > 1).all(axis=0).sum()) for iv in perm_src)
    sim = []
    for _ in range(4000):
        t = 0
        for iv in perm_src:
            q = np.array([rng.permutation(row[nw]) for row in iv])
            t += int((q > 1).all(axis=0).sum())
        sim.append(t)
    cells = pd.DataFrame(cells)
    nonwinter = cells[~cells["month"].isin(["січ", "лют", "бер"])]
    base = dict(cells=len(perm_src) * 9, observed=obs, chance_mean=round(float(np.mean(sim)), 1),
                chance_p95=float(np.percentile(sim, 95)), p_value=round(float(np.mean(np.array(sim) >= obs)), 3),
                group_feb_index=round(ref_feb, 2), group_feb_ci90=[round(float(x), 2) for x in ref["feb"]],
                robust_cells_total=int(cells["robust"].sum()), robust_cells_outside_jan_mar=int(nonwinter["robust"].sum()),
                segments=int(cells[["dimension", "segment"]].drop_duplicates().shape[0]))
    return cells, pd.DataFrame(feb_rows), base


# ---------------------------------------------------------------- графіки
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def chart_units_vs_value(t: pd.DataFrame, path: Path, title: str, sort: bool = True):
    t = t.sort_values("Частка вартості FY24, %") if sort else t.iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(t) + 1.6))
    ax.barh(y + 0.2, t["Частка штук FY24, %"], height=0.36, color=BLUE, label="частка проданих штук")
    ax.barh(y - 0.2, t["Частка вартості FY24, %"], height=0.36, color=ORANGE, label="частка вартості (штуки × прайс)")
    for i, (u, v) in enumerate(zip(t["Частка штук FY24, %"], t["Частка вартості FY24, %"])):
        ax.text(u + 0.4, i + 0.2, f"{u:.0f}%", va="center", fontsize=8, color=INK2)
        ax.text(v + 0.4, i - 0.2, f"{v:.0f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, t.index, color=INK)
    _style(ax)
    ax.set_xlabel(f"% від: {SCOPE_LABEL}, FY2024 (лис 2023 – жов 2024)", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_heatmap(idx: pd.DataFrame, path: Path, title: str, note: str):
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(idx) + 1.9))
    # дивергентна шкала навколо 1,0: синій — нижче середнього, помаранчевий — вище
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("d", ["#257de0", "#f2f2f2", "#f47230"])
    norm = TwoSlopeNorm(vmin=0.4, vcenter=1.0, vmax=2.4)
    ax.imshow(idx.values, cmap=cmap, norm=norm, aspect="auto")
    for i in range(idx.shape[0]):
        for j in range(idx.shape[1]):
            v = idx.values[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                    color=INK)
    ax.set_xticks(range(12), FY_MONTHS, color=INK)
    ax.set_yticks(range(len(idx)), idx.index, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold")
    fig.text(0.01, 0.01, note, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "inputs" / "12_11_2024_140029.xlsx"))
    ap.add_argument("--with-engines", action="store_true", help="додати «Двигуни», фільтри й паси для тракторів")
    args = ap.parse_args()
    global OUT, SCOPE_LABEL
    if args.with_engines:
        OUT = OUT.parent / "out_with_engines"
        SCOPE_LABEL = "B + двигуни, фільтри й паси"
    OUT.mkdir(parents=True, exist_ok=True)

    attr, S, H = load(Path(args.source), args.with_engines)
    engine_dropped = attr.attrs.get("engine_dropped", [])
    summary: dict = {"sku": int(len(attr))}
    cohort = S.notna().all(axis=1)
    summary["stable_cohort_sku"] = int(cohort.sum())

    # 1. Штуки vs вартість по сегментах
    tabs = {}
    for key, fname in (("system", "segments_system"), ("sys_class", "segments_sys_class"),
                       ("cc_family", "segments_cc_family"), ("price_band", "segments_price_band"),
                       ("series", "segments_series"), ("ret", "segments_return"), ("icc", "segments_icc")):
        t = segment_table(attr, S, H, key)
        if key == "cc_family":
            t = t.reindex([c for c in CC_ORDER if c in t.index])
        if key == "price_band":
            t = t.reindex(PRICE_LABELS)
        t.round(2).to_csv(OUT / f"{fname}.csv", encoding="utf-8-sig")
        tabs[key] = t
    total = segment_table(attr.assign(all=SCOPE_LABEL), S, H, "all")
    total.round(2).to_csv(OUT / "segments_total.csv", encoding="utf-8-sig")
    summary["fy24_units"] = float(total["Штуки FY24"].iloc[0])
    summary["fy24_value"] = round(float(total["Вартість FY24"].iloc[0]), 0)
    summary["snapshot_turnover"] = round(float(total["Оборотність (знімок)"].iloc[0]), 2)
    summary["stock_cover_months"] = round(float(total["Покриття залишком, міс."].iloc[0]), 1)

    chart_units_vs_value(tabs["system"], OUT / "01_units_vs_value_system.png",
                         "Штуки і гроші — різні картини: системи трактора")
    chart_units_vs_value(tabs["cc_family"], OUT / "02_units_vs_value_cc.png",
                         "Штуки і гроші за критичністю деталі (Critical Code)")
    chart_units_vs_value(tabs["price_band"], OUT / "03_units_vs_value_price.png",
                         "Штуки і гроші за ціновим діапазоном (прайс за од.)", sort=False)

    # Парето за вартістю
    f24 = fy_cols(S, 2024)
    v24 = (S[f24].sum(axis=1, min_count=1).fillna(0) * attr["price"]).sort_values(ascending=False)
    u24 = S[f24].sum(axis=1, min_count=1).fillna(0).sort_values(ascending=False)
    cv = v24.cumsum() / v24.sum()
    cu_ = u24.cumsum() / u24.sum()
    summary["pareto"] = {
        "sku_for_80pct_value": int((cv < 0.8).sum() + 1),
        "sku_for_80pct_units": int((cu_ < 0.8).sum() + 1),
        "overlap_top_value_and_top_units": int(len(set(cv[cv < 0.8].index) & set(cu_[cu_ < 0.8].index))),
    }
    abc = pd.Series("C", index=attr.index)
    abc[cv[cv <= 0.8].index] = "A"
    abc[cv[(cv > 0.8) & (cv <= 0.95)].index] = "B"
    abc[v24[v24 == 0].index] = "без продажів FY24"
    attr["abc_value"] = abc

    # 2. Сезонність по сегментах (стала когорта)
    seas_rows = []
    heat_sys_u, heat_sys_v, heat_cc_u, heat_cc_v = {}, {}, {}, {}
    for key, store_u, store_v, order in (("system", heat_sys_u, heat_sys_v, None),
                                         ("cc_family", heat_cc_u, heat_cc_v, CC_ORDER),
                                         ("sys_class", {}, {}, None), ("price_band", {}, {}, PRICE_LABELS)):
        groups = order if order else sorted(attr[key].unique())
        for gname in groups:
            mask = cohort & (attr[key] == gname)
            if mask.sum() < 30:
                continue
            for measure, price in (("штуки", None), ("вартість", attr["price"])):
                idx = seasonal_indices(S, price, mask)
                avg = idx.loc["середнє"]
                winter = idx.loc[["FY2022", "FY2023", "FY2024"], ["січ", "лют", "бер"]].sum(axis=1) / 12
                rec = dict(dimension=key, segment=gname, measure=measure, cohort_sku=int(mask.sum()),
                           annual_units_fy24=float(S.loc[mask, f24].sum().sum()),
                           peak_month=avg.idxmax(), peak_index=round(avg.max(), 2),
                           jan_mar_share_pct=round(100 * avg[["січ", "лют", "бер"]].sum() / 12, 1),
                           jan_mar_share_min_pct=round(100 * winter.min(), 1),
                           jan_mar_share_max_pct=round(100 * winter.max(), 1),
                           summer_jun_aug_share_pct=round(100 * avg[["чер", "лип", "сер"]].sum() / 12, 1))
                rec.update({f"idx_{m}": round(avg[m], 3) for m in FY_MONTHS})
                rec.update({f"FY{y}_{m}": round(idx.loc[f'FY{y}', m], 3) for y in (2022, 2023, 2024) for m in FY_MONTHS})
                seas_rows.append(rec)
                if key == "system":
                    (store_u if measure == "штуки" else store_v)[gname] = avg
                if key == "cc_family":
                    (store_u if measure == "штуки" else store_v)[gname] = avg
    seas = pd.DataFrame(seas_rows)
    seas.to_csv(OUT / "seasonality_by_segment.csv", index=False, encoding="utf-8-sig")
    all_u_t = seasonal_indices(S, None, cohort)
    all_v_t = seasonal_indices(S, attr["price"], cohort)
    all_u, all_v = all_u_t.loc["середнє"], all_v_t.loc["середнє"]
    extra = []
    for measure, avg, tbl in (("штуки", all_u, all_u_t), ("вартість", all_v, all_v_t)):
        rec = dict(dimension="all", segment=f"Усе: {SCOPE_LABEL}", measure=measure, cohort_sku=int(cohort.sum()),
                   annual_units_fy24=float(S.loc[cohort, f24].sum().sum()), peak_month=avg.idxmax(),
                   peak_index=round(avg.max(), 2), jan_mar_share_pct=round(100 * avg[["січ", "лют", "бер"]].sum() / 12, 1),
                   summer_jun_aug_share_pct=round(100 * avg[["чер", "лип", "сер"]].sum() / 12, 1))
        rec.update({f"idx_{m}": round(avg[m], 3) for m in FY_MONTHS})
        rec.update({f"FY{y}_{m}": round(tbl.loc[f'FY{y}', m], 3) for y in (2022, 2023, 2024) for m in FY_MONTHS})
        extra.append(rec)
    seas = pd.concat([seas, pd.DataFrame(extra)], ignore_index=True)

    # Помісячні ряди сегментів (усі SKU і стала когорта; штуки й вартість) — для графіків сторінки 3a
    mon_rows = []
    labels = [str(p) for p in S.columns]
    V = S.mul(attr["price"], axis=0)
    seg_dims = [("all", pd.Series(f"Усе: {SCOPE_LABEL}", index=attr.index)), ("system", attr["system"]),
                ("cc_family", attr["cc_family"]), ("price_band", attr["price_band"]), ("series", attr["series"])]
    for dim, keycol in seg_dims:
        for gname in sorted(keycol.unique()):
            sel = keycol == gname
            for base, mask in (("all", sel), ("cohort", sel & cohort)):
                if mask.sum() == 0:
                    continue
                for measure, X in (("штуки", S), ("вартість", V)):
                    vals = X[mask].sum(axis=0, min_count=1).fillna(0).round(1).tolist()
                    mon_rows.append(dict(dimension=dim, segment=gname, base=base, measure=measure,
                                         sku=int(mask.sum()), **dict(zip(labels, vals))))
    pd.DataFrame(mon_rows).to_csv(OUT / "monthly_by_segment.csv", index=False, encoding="utf-8-sig")

    # Які сезонні відмінності надійні, а які — шум (див. robustness)
    rob_cells, rob_feb, rob_base = robustness(attr, S, cohort)
    rob_cells.to_csv(OUT / "robustness_cells.csv", index=False, encoding="utf-8-sig")
    rob_feb.to_csv(OUT / "robustness_feb.csv", index=False, encoding="utf-8-sig")
    seas.to_csv(OUT / "seasonality_by_segment.csv", index=False, encoding="utf-8-sig")
    summary["robustness"] = rob_base
    summary["group_jan_mar_share_units_pct"] = round(100 * all_u[["січ", "лют", "бер"]].sum() / 12, 1)
    summary["group_jan_mar_share_value_pct"] = round(100 * all_v[["січ", "лют", "бер"]].sum() / 12, 1)

    hs = pd.DataFrame(heat_sys_v).T
    hs.loc[f"Усе: {SCOPE_LABEL}"] = all_v
    hs = hs.sort_values("лют", ascending=False)
    chart_heatmap(hs, OUT / "04_seasonality_system_value.png",
                  "Сезонний індекс у вартості: системи трактора (1,00 = середній місяць)",
                  "Стала когорта (SKU з усіма 36 місяцями), кожен FY нормовано на свій середній місяць, середнє FY2022–FY2024.")
    hc = pd.DataFrame(heat_cc_v).T
    hc.loc[f"Усе: {SCOPE_LABEL}"] = all_v
    chart_heatmap(hc, OUT / "05_seasonality_cc_value.png",
                  "Сезонний індекс у вартості: класи критичності (1,00 = середній місяць)",
                  "Стала когорта, середнє FY2022–FY2024. Малі класи (<30 SKU у когорті) не показано.")
    hsu = pd.DataFrame(heat_sys_u).T
    hsu.loc[f"Усе: {SCOPE_LABEL}"] = all_u
    hsu = hsu.reindex(hs.index)
    chart_heatmap(hsu, OUT / "06_seasonality_system_units.png",
                  "Сезонний індекс у штуках: системи трактора (для порівняння з вартістю)",
                  "Стала когорта, середнє FY2022–FY2024.")

    # 3. Типи попиту (Syntetos–Boylan) — останні 24 міс.
    last24 = S.columns[-24:]
    res = [sbc_class(r) for r in S[last24].values]
    attr["demand_class"] = [r[0] for r in res]
    attr["adi"] = [r[1] for r in res]
    attr["cv2"] = [r[2] for r in res]
    attr["months_with_sales_24"] = [r[3] for r in res]
    attr["u24"] = S[f24].sum(axis=1, min_count=1).fillna(0)
    attr["v24"] = attr["u24"] * attr["price"]
    attr["hits24"] = H[f24].sum(axis=1, min_count=1).fillna(0)
    dc = attr.groupby("demand_class").agg(SKU=("sku", "size"), value_fy24=("v24", "sum"), units_fy24=("u24", "sum"))
    dc["value_share_pct"] = (100 * dc["value_fy24"] / dc["value_fy24"].sum()).round(1)
    dc["units_share_pct"] = (100 * dc["units_fy24"] / dc["units_fy24"].sum()).round(1)
    dc.round(1).to_csv(OUT / "demand_classes.csv", encoding="utf-8-sig")
    ct = pd.crosstab(attr["cc_family"], attr["demand_class"]).reindex(CC_ORDER)
    ct.to_csv(OUT / "demand_class_x_cc.csv", encoding="utf-8-sig")
    ctv = pd.crosstab(attr["cc_family"], attr["demand_class"], values=attr["v24"], aggfunc="sum").reindex(CC_ORDER).fillna(0)
    (100 * ctv / ctv.values.sum()).round(1).to_csv(OUT / "demand_class_x_cc_value_pct.csv", encoding="utf-8-sig")

    # 4. Хіти: межа «3 клієнти» × критичність
    attr["hits_band"] = pd.cut(attr["hits24"], [-0.1, 0, 2, 3, 9, np.inf],
                               labels=["0", "1–2", "рівно 3", "4–9", "10+"]).astype(str)
    hb = pd.crosstab(attr["cc_family"], attr["hits_band"]).reindex(CC_ORDER)[["0", "1–2", "рівно 3", "4–9", "10+"]]
    hb.to_csv(OUT / "hits_x_cc.csv", encoding="utf-8-sig")
    hbv = pd.crosstab(attr["cc_family"], attr["hits_band"], values=attr["v24"], aggfunc="sum").reindex(CC_ORDER)
    hbv = hbv[["0", "1–2", "рівно 3", "4–9", "10+"]].fillna(0)
    hbv.round(0).to_csv(OUT / "hits_x_cc_value.csv", encoding="utf-8-sig")
    machine_down = attr["cc_base"].isin([11, 12, 13, 14])
    low_hits = attr["hits24"].between(1, 3)
    summary["hits"] = {
        "sku_hits_1_3_fy24": int(low_hits.sum()),
        "of_them_machine_down_cc_11_12_13_14_incl_slow": int((low_hits & machine_down).sum()),
        "value_share_of_low_hit_sku_pct": round(100 * attr.loc[low_hits, "v24"].sum() / attr["v24"].sum(), 1),
    }

    # 5. Ризики запасу
    crit = attr["cc"].isin([11, 12, 13, 14])
    no_cover = (attr["stock"] <= 0) & (attr["ordered"] <= 0)
    risk_short = attr[crit & (attr["hits24"] >= 4) & no_cover].copy()
    risk_short.sort_values("v24", ascending=False).to_csv(OUT / "risk_critical_no_stock.csv", index=False, encoding="utf-8-sig")
    l24 = S[S.columns[-24:]].sum(axis=1, min_count=1).fillna(0)
    dead = attr[(attr["stock"] > 0) & (l24 == 0)].copy()
    dead["stock_v"] = dead["stock"] * dead["price"]
    dead_tab = dead.groupby(["ret", "cc_family"]).agg(SKU=("sku", "size"), stock_value=("stock_v", "sum")).round(0)
    dead_tab.to_csv(OUT / "dead_stock_24m.csv", encoding="utf-8-sig")
    stock_v = (attr["stock"] * attr["price"]).sum()
    summary["risk"] = {
        "critical_cc_11_14_hits4plus_no_stock_no_order_sku": int(len(risk_short)),
        "their_fy24_value": round(float(risk_short["v24"].sum()), 0),
        "stock_no_sales_24m_sku": int(len(dead)),
        "stock_no_sales_24m_value": round(float(dead["stock_v"].sum()), 0),
        "stock_no_sales_24m_value_share_pct": round(100 * dead["stock_v"].sum() / stock_v, 1),
        "of_it_non_returnable_E_value": round(float(dead.loc[dead["ret"].str.startswith("E"), "stock_v"].sum()), 0),
    }

    # 6. Newsvendor → рівень сервісу → COEFF
    nv = newsvendor_table()
    nv.to_csv(OUT / "newsvendor_critical_fractile.csv", index=False, encoding="utf-8-sig")
    base = nv[nv["scenario"] == "базовий"].pivot(index="cc_family", columns="ret", values="critical_fractile")
    summary["newsvendor_base"] = base.round(3).to_dict()
    # Сезонні профілі класів CC у ШТУКАХ (COEFF множиться на SOLD у штуках)
    idx_by_family = {}
    for fam in CC_ORDER[:6]:
        mask = cohort & (attr["cc_family"] == fam)
        idx_by_family[fam] = seasonal_indices(S, None, mask).loc["середнє FY23–24"].values
    service = {fam: float(nv[(nv["scenario"] == "базовий") & (nv["cc_family"] == fam)]["critical_fractile"].min())
               for fam in idx_by_family}
    # верхня межа сервісу 0,98: на рідкому попиті вищі цілі дають непропорційний запас
    service = {k: min(v, 0.98) for k, v in service.items()}
    variants = {
        "S3: L=3, R=1, усі SKU з продажами": dict(L=3, R=1, min_hits=0),
        "S3: L=3, R=1, лише SKU з ≥3 хітами": dict(L=3, R=1, min_hits=3),
        "SY: L=1, R=1, усі SKU з продажами": dict(L=1, R=1, min_hits=0),
    }
    parts = []
    for vname, kw in variants.items():
        c = coeff_by_month(attr, S, idx_by_family, service, **kw)
        c.insert(0, "variant", vname)
        parts.append(c)
    coeff = pd.concat(parts, ignore_index=True)
    coeff.to_csv(OUT / "coeff_by_month_cc.csv", index=False, encoding="utf-8-sig")
    main_v = coeff[coeff["variant"] == list(variants)[0]]
    piv = main_v.pivot(index="cc_family", columns="order_month", values="COEFF")[FY_MONTHS].reindex(CC_ORDER[:6])
    piv.to_csv(OUT / "coeff_pivot.csv", encoding="utf-8-sig")
    summary["coeff_range_by_variant"] = {v: [float(g["COEFF"].min()), float(g["COEFF"].max())]
                                         for v, g in coeff.groupby("variant")}
    summary["coeff_september_by_variant"] = {
        v: g[g["order_month"] == "вер"].set_index("cc_family")["COEFF"].to_dict() for v, g in coeff.groupby("variant")}
    summary["service_used"] = service

    # Фактичне «покриття» на зрізі (листопад) як неявний COEFF: (залишок − резерв + замовлено)/SOLD
    imp = attr.assign(pos=attr["stock"] - attr["reserve"] + attr["ordered"])
    imp = imp[imp["u24"] > 0]
    g = imp.groupby("cc_family")
    ic = pd.DataFrame({
        # у штуках — та сама база, що й розрахунковий COEFF (ціль у шт / SOLD у шт)
        "implied_COEFF_units": g.apply(lambda d: d["pos"].sum() / d["u24"].sum()),
        "implied_COEFF_value_weighted": g.apply(lambda d: (d["pos"] * d["price"]).sum() / d["v24"].sum()),
    }).reindex(CC_ORDER)
    ic.round(3).to_csv(OUT / "implied_coeff_snapshot.csv", encoding="utf-8-sig")
    summary["implied_coeff_snapshot"] = ic.round(3).dropna().to_dict()

    if attr["is_engine"].any():
        e = attr[attr["is_engine"]]
        by_disp = e.groupby("series").agg(SKU=("sku", "size"), units_fy24=("u24", "sum"), value_fy24=("v24", "sum"))
        by_disp["value_share_of_engines_pct"] = 100 * by_disp["value_fy24"] / by_disp["value_fy24"].sum()
        by_disp.round(1).to_csv(OUT / "engines_by_displacement.csv", encoding="utf-8-sig")
        by_tag = e.groupby("engine_tag").agg(SKU=("sku", "size"), value_fy24=("v24", "sum"))
        by_tag["value_share_pct"] = 100 * by_tag["value_fy24"] / by_tag["value_fy24"].sum()
        by_tag.round(1).to_csv(OUT / "engine_prefix_tags.csv", encoding="utf-8-sig")
        pd.DataFrame(engine_dropped).to_csv(OUT / "engine_excluded_combine_prefix.csv", index=False, encoding="utf-8-sig")
        summary["engines"] = {
            "sku": int(len(e)),
            "excluded_combine_prefix_sku": len(engine_dropped),
            "units_fy24": float(e["u24"].sum()),
            "value_fy24": round(float(e["v24"].sum()), 0),
            "share_of_scope_value_pct": round(100 * e["v24"].sum() / attr["v24"].sum(), 1),
            "share_of_scope_units_pct": round(100 * e["u24"].sum() / attr["u24"].sum(), 1),
            "b_value_fy24": round(float(attr.loc[attr["sys_class"].ne("Двигун") & attr["sys_class"].ne("Фільтри й паси"), "v24"].sum()), 0),
            "tags": by_tag["SKU"].to_dict(),
        }
    fb = attr[attr["sys_class"] == "Фільтри й паси"]
    if len(fb):
        summary["filters_belts"] = {
            "sku": int(len(fb)),
            "by_type": fb.groupby("system")["sku"].size().to_dict(),
            "units_fy24": float(fb["u24"].sum()),
            "value_fy24": round(float(fb["v24"].sum()), 0),
            "share_of_scope_value_pct": round(100 * fb["v24"].sum() / attr["v24"].sum(), 1),
            "share_of_scope_units_pct": round(100 * fb["u24"].sum() / attr["u24"].sum(), 1),
            "cc_counts": {str(k): int(v) for k, v in fb["cc"].value_counts().items()},
        }
    attr.drop(columns=["pack"]).to_csv(OUT / "sku_segments.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
