#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代表都市・代表日の晴天日 水平面天空日射量（・水平面直達日射量）の計算方式別比較

  Bouguer系 : 直達 Bouguer式 ＋ 天空 Berlage式／永田式／Liu-Jordan式
              大気透過率は理科年表 12時の月別平年値の4地点平均（全国一律・終日一定、暫定運用）
  ASHRAE    : 改訂晴天モデル（τモデル）。τb・τd は ASHRAE 2025 Fundamentals Ch.14 の都市別・月別値
  太陽位置  : heat_load_calc と同じ式（clearsky_common.py）

出力: 日積算の比較表（CSV）、時刻別値（CSV）、時刻別の比較図（PNG）
clearsky_common.py と同じフォルダに置いて実行してください。
"""

import datetime as dt
import numpy as np
import pandas as pd
import clearsky_common as cc

# =============================================================================
# 設定
# =============================================================================
DATES = ["08-15"]               # 代表日（MM-DD、複数可）
YEAR  = 2025                    # 日付→年通算日の変換用

# 代表都市：表示名、ASHRAE表の地点名（τの参照用）、緯度、経度
CITIES = [
    ("札幌", "SAPPORO", 43.060, 141.329),
    ("東京", "TOKYO",   35.692, 139.751),
    ("大阪", "OSAKA",   34.682, 135.519),
    ("福岡", "FUKUOKA", 33.582, 130.376),
    ("那覇", "NAHA",    26.207, 127.687),
]

# ASHRAE τ の表（抽出済み CSV：station, taub_Jan … taub_Dec, taud_Jan … taud_Dec を含む）
ASHRAE_TAU_CSV = "ashrae2025_japan_clearsky_full.csv"
ASHRAE_COEF    = "2013"         # 2025年版の表は 2013/2017年版の係数式と組み合わせる

TRUE_SOLAR_TIME = True          # True: 真太陽時で計算 / False: 日本標準時（経度・均時差を考慮）
DT_MIN = 1.0                    # 時間刻み [分]
J0     = 1361.0                 # 太陽定数（Bouguer系）[W/m2]
P_MONTHLY = cc.P_MONTHLY        # 月別大気透過率（Bouguer系）

METHODS = ["Berlage", "Nagata", "Liu-Jordan", "ASHRAE"]
MAKE_PLOT = True
OUT_PREFIX = "sky_diffuse_by_method"

# =============================================================================
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def run():
    tau = pd.read_csv(ASHRAE_TAU_CSV).set_index("station")
    to_mj = DT_MIN * 60 / 1e6
    daily, hourly = [], []
    for mmdd in DATES:
        day = dt.date.fromisoformat(f"{YEAR}-{mmdd}")
        d, mon = day.timetuple().tm_yday, day.month
        P = P_MONTHLY[mon]
        for name, stn, lat, lon in CITIES:
            g = cc.day_geometry(lat, d, dt_min=DT_MIN, lon_deg=lon, true_solar_time=TRUE_SOLAR_TIME, j0=J0)
            res = {}
            Idn = cc.direct_normal_bouguer(g, P)
            for m in ("Berlage", "Nagata", "Liu-Jordan"):
                if m in METHODS:
                    res[m] = (Idn * g["sin_h"], cc.sky_horizontal(g, P, m))
            if "ASHRAE" in METHODS:
                tb = tau.loc[stn, f"taub_{MONTH_ABBR[mon - 1]}"]
                td = tau.loc[stn, f"taud_{MONTH_ABBR[mon - 1]}"]
                Ib, Id = cc.ashrae_clear_sky(g, tb, td, coef=ASHRAE_COEF)
                res["ASHRAE"] = (Ib * g["sin_h"], Id)
            i_noon = int(np.argmin(abs(g["t"] - 12.0)))
            for m in METHODS:
                dirh, sky = res[m]
                daily.append(dict(date=mmdd, city=name, lat=lat, method=m,
                                  P=P if m != "ASHRAE" else np.nan,
                                  taub=tb if m == "ASHRAE" else np.nan,
                                  taud=td if m == "ASHRAE" else np.nan,
                                  sky_horiz_MJ=sky.sum() * to_mj,
                                  direct_horiz_MJ=dirh.sum() * to_mj,
                                  global_horiz_MJ=(sky + dirh).sum() * to_mj,
                                  sky_fraction=sky.sum() / (sky + dirh).sum(),
                                  sky_noon_W=sky[i_noon]))
                # 時刻別（毎正時の値）
                for hh in range(4, 21):
                    k = np.argmin(abs(g["t"] - hh))
                    if abs(g["t"][k] - hh) <= DT_MIN / 60:
                        hourly.append(dict(date=mmdd, city=name, method=m, hour=hh,
                                           sky_horiz_W=sky[k], direct_horiz_W=dirh[k]))
            if MAKE_PLOT:
                hourly_plot.setdefault(mmdd, {})[name] = (g["t"], {m: res[m][1] for m in METHODS})

    daily, hourly = pd.DataFrame(daily), pd.DataFrame(hourly)
    daily.to_csv(f"{OUT_PREFIX}_daily.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    hourly.to_csv(f"{OUT_PREFIX}_hourly.csv", index=False, float_format="%.2f", encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    for mmdd in DATES:
        sub = daily[daily.date == mmdd]
        print(f"\n=== {mmdd}  水平面天空日射量 日積算 [MJ/m2] ===")
        print(sub.pivot_table(index="city", columns="method", values="sky_horiz_MJ", sort=False)[METHODS].round(2).to_string())
        print(f"--- {mmdd}  水平面直達日射量 日積算 [MJ/m2] ---")
        print(sub.pivot_table(index="city", columns="method", values="direct_horiz_MJ", sort=False)[METHODS].round(2).to_string())
        print(f"--- {mmdd}  水平面天空日射量 正午 [W/m2] ---")
        print(sub.pivot_table(index="city", columns="method", values="sky_noon_W", sort=False)[METHODS].round(0).to_string())
    if MAKE_PLOT:
        plot()
    return daily, hourly


hourly_plot = {}


def plot():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ["Yu Gothic", "Meiryo", "MS Gothic", "IPAexGothic", "Noto Sans CJK JP"]:
        if fam in installed:                      # 使える日本語フォントを1つ選ぶ
            plt.rcParams["font.family"] = fam
            break
    style = {"Berlage": ("#8a8a8a", "-"), "Nagata": ("#1f4e9c", "-"),
             "Liu-Jordan": ("#b8b8b8", "--"), "ASHRAE": ("#c26a00", "-")}
    for mmdd, data in hourly_plot.items():
        n = len(data)
        fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 2.8), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (name, (t, sky)) in zip(axes, data.items()):
            for m in METHODS:
                c, ls = style[m]
                ax.plot(t, sky[m], color=c, ls=ls, lw=1.3, label=m)
            ax.set_title(name)
            ax.set_xticks([6, 12, 18]); ax.set_xlim(4, 20)
            ax.set_xlabel("時刻 [h]")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("水平面天空日射量 [W/m²]")
        axes[0].legend(fontsize=7, frameon=False, loc="upper left")
        fig.suptitle(f"晴天日 水平面天空日射量の計算方式別比較（{mmdd}）", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{OUT_PREFIX}_{mmdd.replace('-', '')}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    run()
