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


def main():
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
