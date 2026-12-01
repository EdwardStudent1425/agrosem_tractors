"""Збирає дані сторінки переаналізу з reanalysis/out і reanalysis/out_with_engines.

    python reanalysis/build_page.py   →  html/5_reanalysis.html (шаблон: reanalysis/page/template.html)
Спершу запустіть segment_analysis.py в обох режимах.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
M = ["лис", "гру", "січ", "лют", "бер", "кві", "тра", "чер", "лип", "сер", "вер", "жов"]


def rd(path, **kw):
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def seg(out, name):
    t = rd(out / f"segments_{name}.csv", index_col=0)
    cols = {"SKU": "sku", "Штуки FY24": "units", "Вартість FY24": "value", "Частка штук FY24, %": "us",
            "Частка вартості FY24, %": "vs", "Середня ціна проданої од.": "avgp", "Штук на хіт": "uph",
            "Ріст вартості FY22→FY24, %": "gv", "Ріст штук FY22→FY24, %": "gu", "Оборотність (знімок)": "turn",
            "Покриття залишком, міс.": "cover", "Залишок, вартість": "stockv"}
    t = t[list(cols)].rename(columns=cols).round(2)
    return [{"name": i, **r} for i, r in zip(t.index, t.to_dict("records"))]


def scope(out):
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    d = {"summary": s}
    for n in ("system", "cc_family", "price_band", "sys_class", "series", "return"):
        d[n] = seg(out, n)
    se = rd(out / "seasonality_by_segment.csv")
    d["seas"] = [
        {"dim": r["dimension"], "seg": r["segment"], "measure": r["measure"], "n": int(r["cohort_sku"]),
         "jm": r["jan_mar_share_pct"], "su": r["summer_jun_aug_share_pct"],
         "idx": [round(r[f"idx_{m}"], 2) for m in M],
         "years": ([[round(r[f"FY{y}_{m}"], 2) for m in M] for y in (2022, 2023, 2024)]
                   if f"FY2022_{M[0]}" in r and pd.notna(r.get(f"FY2022_{M[0]}")) else None)}
        for _, r in se.iterrows()]
    dc = rd(out / "demand_classes.csv")
    d["demand"] = dc.round(1).to_dict("records")
    h = rd(out / "hits_x_cc.csv", index_col=0)
    hv = rd(out / "hits_x_cc_value.csv", index_col=0)
    d["hits"] = {"cols": list(h.columns), "rows": [{"name": i, "n": list(map(int, h.loc[i])),
                                                    "v": list(map(float, hv.loc[i]))} for i in h.index]}
    ds = rd(out / "dead_stock_24m.csv")
    d["dead"] = ds.to_dict("records")
    c = rd(out / "coeff_by_month_cc.csv")
    d["coeff"] = {v: {fam: g2.set_index("order_month").loc[M, "COEFF"].round(2).tolist()
                      for fam, g2 in g.groupby("cc_family")} for v, g in c.groupby("variant")}
    d["coeff_nosafety"] = {fam: g.set_index("order_month").loc[M, "COEFF_no_safety"].round(2).tolist()
                           for fam, g in c[c["variant"] == c["variant"].iloc[0]].groupby("cc_family")}
    ic = rd(out / "implied_coeff_snapshot.csv", index_col=0)
    d["implied"] = [{"name": i, "u": r["implied_COEFF_units"], "v": r["implied_COEFF_value_weighted"]}
                    for i, r in ic.round(2).iterrows()]
    if (out / "engines_by_displacement.csv").exists():
        d["eng_disp"] = rd(out / "engines_by_displacement.csv").round(1).to_dict("records")
        d["eng_tags"] = rd(out / "engine_prefix_tags.csv").round(1).to_dict("records")
        d["eng_excluded"] = rd(out / "engine_excluded_combine_prefix.csv").to_dict("records")
    return d


def robust_data():
    """Результати перевірки надійності сезонних відмінностей для сторінки 3a."""
    ob, oe = HERE / "out", HERE / "out_with_engines"
    base = json.loads((ob / "summary.json").read_text(encoding="utf-8"))["robustness"]
    ref, lo, hi = base["group_feb_index"], base["group_feb_ci90"][0], base["group_feb_ci90"][1]
    feb_b, cells_b = rd(ob / "robustness_feb.csv"), rd(ob / "robustness_cells.csv")
    feb_e, cells_e = rd(oe / "robustness_feb.csv"), rd(oe / "robustness_cells.csv")

    def rob_feb(cells, dim, seg):
        c = cells[(cells["dimension"] == dim) & (cells["segment"] == seg) & (cells["month"] == "лют")]
        return bool(c["robust"].iloc[0])

    feb = []
    for _, r in feb_b.iterrows():
        feb.append(dict(dim=r["dimension"], seg=r["segment"], n=int(r["cohort_sku"]), feb=r["feb_index_value"],
                        lo=r["ci90_low"], hi=r["ci90_high"], vs=r["vs_group"], top1=r["top1_sku_share"],
                        robust=rob_feb(cells_b, r["dimension"], r["segment"])))
    ext = feb_e[(feb_e["dimension"] == "system") & feb_e["segment"].str.startswith(("Двигун", "Фільтри", "Паси"))]
    for _, r in ext.iterrows():
        vs = "сильніший" if r["ci90_low"] > hi else "слабший" if r["ci90_high"] < lo else "не відрізняється"
        feb.append(dict(dim="extended", seg=r["segment"], n=int(r["cohort_sku"]), feb=r["feb_index_value"],
                        lo=r["ci90_low"], hi=r["ci90_high"], vs=vs, top1=r["top1_sku_share"],
                        robust=rob_feb(cells_e, "system", r["segment"])))
    # особливості, які ми раніше вважали стійкими: (розріз, сегмент, місяць, джерело)
    want = [("system", "Електросистема", "кві"), ("system", "Електросистема", "тра"), ("system", "Електросистема", "вер"),
            ("system", "Кабіна й кузов", "вер"), ("cc_family", "12/13 Простій, <2 год", "тра"), ("cc_family", "12/13 Простій, <2 год", "сер"),
            ("system", "Задній міст", "лис"), ("cc_family", "11 ТО й витратні", "лис"), ("system", "Паливна система", "лис"),
            ("system", "Трансмісія", "жов"), ("system", "Фільтри для тракторів", "кві"), ("system", "Фільтри для тракторів", "сер")]
    claims = []
    for dim, seg, m in want:
        df = cells_e if seg.startswith("Фільтри") else cells_b
        r = df[(df["dimension"] == dim) & (df["segment"] == seg) & (df["month"] == m)].iloc[0]
        claims.append(dict(key=f"{dim}:{seg}", seg=seg, month=m, v=[r["v_FY2022"], r["v_FY2023"], r["v_FY2024"]],
                           u=[r["u_FY2022"], r["u_FY2023"], r["u_FY2024"]], boot=r["bootstrap_share"],
                           top1=r["top1_sku_share"], robust=bool(r["robust"])))
    outside = cells_e[cells_e["robust"] & ~cells_e["month"].isin(["січ", "лют", "бер"]) & (cells_e["dimension"] == "system")]
    outside = [dict(seg=r["segment"], month=r["month"], v=[r["v_FY2022"], r["v_FY2023"], r["v_FY2024"]],
                    u=[r["u_FY2022"], r["u_FY2023"], r["u_FY2024"]], boot=r["bootstrap_share"], top1=r["top1_sku_share"])
               for _, r in outside.iterrows()]
    return {"baseline": base, "feb": feb, "claims": claims, "outside": outside}


def seasonality_js():
    """html/data/seasonality_v2.js — помісячні ряди сегментів для сторінки 3a."""
    labels = {"all": "Група", "system": "Система трактора", "cc_family": "Критичність (Critical Code)",
              "price_band": "Ціна за одиницю", "series": "Серія"}
    segs = []

    def add(df, dim, seg, label, group):
        part = df[(df["dimension"] == dim) & (df["segment"] == seg)]
        months = [c for c in df.columns if c[:2] == "20"]
        rec = {"key": f"{dim}:{seg}", "label": label, "group": group}
        for base in ("all", "cohort"):
            p = part[part["base"] == base]
            if p.empty:
                continue
            rec[base] = {"u": p[p["measure"] == "штуки"][months].iloc[0].round(0).astype(int).tolist(),
                         "v": p[p["measure"] == "вартість"][months].iloc[0].round(0).astype(int).tolist(),
                         "sku": int(p["sku"].iloc[0])}
        segs.append(rec)
        return months

    b = rd(HERE / "out" / "monthly_by_segment.csv")
    months = add(b, "all", "Усе: група B", "Уся група B", labels["all"])
    order = {"cc_family": ["11 ТО й витратні", "12/13 Простій, <2 год", "14 Простій, >2 год", "15 Знос/ремонт",
                           "20 Капремонт (re-life)", "21 Метизи", "5x Повільні"],
             "price_band": ["<10", "10–50", "50–200", "200–1000", ">1000"]}
    for dim in ("system", "cc_family", "price_band", "series"):
        names = order.get(dim) or sorted(b.loc[b["dimension"] == dim, "segment"].unique())
        for seg in names:
            add(b, dim, seg, seg, labels[dim])
    # Укрупнені групи: суми рядів кількох сегментів (щоб не дивитися кожну систему окремо)
    broad = [
        ("Ходова: трансмісія, мости, рульове й гальма", "system", ["Трансмісія", "Передній міст", "Задній міст", "Рульове й гальма"]),
        ("Гідравліка, паливо, навіска й ВОМ", "system", ["Гідросистема", "Паливна система", "Навіска, ВОМ"]),
        ("Електрика й кабіна", "system", ["Електросистема", "Кабіна й кузов"]),
        ("Машина стоїть (CC 12/13, 14)", "cc_family", ["12/13 Простій, <2 год", "14 Простій, >2 год"]),
        ("Плановий ремонт і знос (CC 15, 20)", "cc_family", ["15 Знос/ремонт", "20 Капремонт (re-life)"]),
        ("ТО й метизи (CC 11, 21)", "cc_family", ["11 ТО й витратні", "21 Метизи"]),
        ("Повільні (CC 5x)", "cc_family", ["5x Повільні"]),
        ("Дешеві (до 50 за од.)", "price_band", ["<10", "10–50"]),
        ("Середні (50–1000 за од.)", "price_band", ["50–200", "200–1000"]),
        ("Дорогі (понад 1000 за од.)", "price_band", [">1000"]),
    ]
    by_key = {s["key"]: s for s in segs}
    broad_recs = []
    for label, dim, parts in broad:
        rec = {"key": f"broad:{label}", "label": label, "group": "Укрупнені групи"}
        for base in ("all", "cohort"):
            src = [by_key[f"{dim}:{p}"][base] for p in parts]
            rec[base] = {m: [sum(x) for x in zip(*[s[m] for s in src])] for m in ("u", "v")}
            rec[base]["sku"] = sum(s["sku"] for s in src)
        broad_recs.append(rec)
    segs[1:1] = broad_recs  # одразу після «Уся група B»

    e = rd(HERE / "out_with_engines" / "monthly_by_segment.csv")
    extra_groups = [
        ("Двигун", "Двигуни (окрема група; частина попиту — від комбайнів)", "engines:all", "Усі деталі двигунів"),
        ("Фільтри для тракторів|Паси для тракторів", "Фільтри й паси для тракторів (окремі групи файлу)", "filters_belts:all", "Фільтри й паси разом"),
    ]
    for pattern, group, key, total_label in extra_groups:
        part = e[(e["dimension"] == "system") & e["segment"].str.match(pattern)]
        for seg in sorted(part["segment"].unique()):
            add(e, "system", seg, seg, group)
        tot = {}  # уся підгрупа = сума її систем
        for base in ("all", "cohort"):
            p = part[part["base"] == base]
            tot[base] = {"u": p[p["measure"] == "штуки"][months].sum().round(0).astype(int).tolist(),
                         "v": p[p["measure"] == "вартість"][months].sum().round(0).astype(int).tolist(),
                         "sku": int(p[p["measure"] == "штуки"]["sku"].sum())}
        segs.append({"key": key, "label": total_label, "group": group, **tot})
    js = "window.AGRO = window.AGRO || {};\nwindow.AGRO.seas2 = " + json.dumps(
        {"months": months, "segs": segs, "robust": robust_data()}, ensure_ascii=False, default=float) + ";\n"
    (HERE.parent / "html" / "data" / "seasonality_v2.js").write_text(js, encoding="utf-8")
    print("seasonality_v2.js", len(js) // 1024, "KB")


BROAD = {
    "system": [("Ходова: трансмісія, мости, рульове й гальма", ["Трансмісія", "Передній міст", "Задній міст", "Рульове й гальма"]),
               ("Гідравліка, паливо, навіска й ВОМ", ["Гідросистема", "Паливна система", "Навіска, ВОМ"]),
               ("Електрика й кабіна", ["Електросистема", "Кабіна й кузов"])],
    "cc_family": [("Машина стоїть (CC 12/13, 14)", ["12/13 Простій, <2 год", "14 Простій, >2 год"]),
                  ("Плановий ремонт і знос (CC 15, 20)", ["15 Знос/ремонт", "20 Капремонт (re-life)"]),
                  ("ТО й метизи (CC 11, 21)", ["11 ТО й витратні", "21 Метизи"]),
                  ("Повільні (CC 5x)", ["5x Повільні"]),
                  ("Інше (9x, 99, 0)", ["9x/99/0 Інше"])],
    "price_band": [("Дешеві (до 50 за од.)", ["<10", "10–50"]), ("Середні (50–1000 за од.)", ["50–200", "200–1000"]),
                   ("Дорогі (понад 1000 за од.)", [">1000"])],
}


def reanalysis_summary_js():
    """html/data/reanalysis_summary.js — підсумки переаналізу для сторінок 1 і 2."""
    out = HERE / "out"
    d = {"summary": json.loads((out / "summary.json").read_text(encoding="utf-8"))}
    for dim in ("system", "cc_family", "price_band"):
        rows = seg(out, dim)
        by = {r["name"]: r for r in rows}
        broad = []
        for label, parts in BROAD[dim]:
            ps = [by[p] for p in parts if p in by]
            broad.append({"name": label, "parts": parts, "sku": sum(p["sku"] for p in ps),
                          "us": round(sum(p["us"] for p in ps), 1), "vs": round(sum(p["vs"] for p in ps), 1)})
        d[dim] = {"rows": rows, "broad": broad}
    d["demand"] = rd(out / "demand_classes.csv").round(1).to_dict("records")
    h = rd(out / "hits_x_cc.csv", index_col=0)
    d["hits"] = {"cols": list(h.columns), "rows": {i: list(map(int, h.loc[i])) for i in h.index}}
    e = json.loads((HERE / "out_with_engines" / "summary.json").read_text(encoding="utf-8"))["engines"]
    d["engines"] = {**e, "tags": rd(HERE / "out_with_engines" / "engine_prefix_tags.csv").round(1).to_dict("records")}
    ext = json.loads((HERE / "out_with_engines" / "summary.json").read_text(encoding="utf-8"))
    d["filters_belts"] = ext["filters_belts"]
    d["extended"] = {k: ext[k] for k in ("sku", "fy24_units", "fy24_value")}
    js = "window.AGRO = window.AGRO || {};\nwindow.AGRO.re = " + json.dumps(d, ensure_ascii=False, default=float) + ";\n"
    (HERE.parent / "html" / "data" / "reanalysis_summary.js").write_text(js, encoding="utf-8")
    print("reanalysis_summary.js", len(js) // 1024, "KB")


def main():
    seasonality_js()
    reanalysis_summary_js()
    nv = rd(HERE / "out" / "newsvendor_critical_fractile.csv")
    data = {"months": M, "b": scope(HERE / "out"), "be": scope(HERE / "out_with_engines"),
            "newsvendor": nv.to_dict("records")}
    tpl = (HERE / "page" / "template.html").read_text(encoding="utf-8")
    js = json.dumps(data, ensure_ascii=False, default=float).replace("</", "<\\/")
    html = tpl.replace("/*__DATA__*/null", js)
    (HERE.parent / "html" / "5_reanalysis.html").write_text(html, encoding="utf-8")
    print("ok", len(html) // 1024, "KB")


if __name__ == "__main__":
    main()
