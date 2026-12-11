#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
晴天日日射量による方位係数の算定（緯度別）

  太陽位置 : heat_load_calc と同じ式（clearsky_common.py）、真太陽時（緯度のみで評価）
  直達日射 : Bouguer式、天空日射 : Berlage式（基本）／永田式／Liu-Jordan式
  鉛直面   : 直達は幾何計算、天空・地面反射は等方性
  大気透過率: 理科年表 12時の月別平年値の4地点平均（終日一定、暫定運用）
  方位係数 : 集計期間の鉛直面日射量の積算値 ÷ 水平面日射量の積算値（上面 = 1.0）

clearsky_common.py と同じフォルダに置いて実行してください。
"""

import datetime as dt
import numpy as np
import pandas as pd
import clearsky_common as cc

# =============================================================================
# 設定
# =============================================================================
PERIOD_START = "07-21"          # 集計期間の開始日（MM-DD）
PERIOD_END   = "08-31"          # 集計期間の終了日（MM-DD、この日を含む）
YEAR         = 2025             # 日付→年通算日の変換用（平年として扱う）

LAT_MIN  = 24.0                 # 緯度範囲 [deg N]
LAT_MAX  = 46.0
LAT_STEP = 1.0                  # 緯度の刻み [deg]

DT_MIN = 1.0                    # 時間刻み [分]
J0     = 1361.0                 # 太陽定数 [W/m2]
RHO    = 0.1                    # 地面反射率（0 で地面反射なし）

DIFFUSE_METHODS = ["Berlage", "Nagata", "Liu-Jordan"]
BASE_METHOD     = "Berlage"     # 画面に方位係数表を出す式

ORIENTATIONS = {"S": 0, "SW": 45, "W": 90, "NW": 135,
                "N": 180, "NE": -135, "E": -90, "SE": -45}   # 南=0、西=+

P_MONTHLY = cc.P_MONTHLY        # 月別大気透過率（変更する場合はここで上書き）
OUT_PREFIX = "clearsky"

# =============================================================================
def period_days():
    d0 = dt.date.fromisoformat(f"{YEAR}-{PERIOD_START}")
    d1 = dt.date.fromisoformat(f"{YEAR}-{PERIOD_END}")
    if d1 < d0:                                   # 年をまたぐ期間
        d1 = dt.date.fromisoformat(f"{YEAR + 1}-{PERIOD_END}")
    return [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]


def run():
    days = period_days()
    lats = np.round(np.arange(LAT_MIN, LAT_MAX + LAT_STEP / 2, LAT_STEP), 6)
    to_mj = DT_MIN * 60 / 1e6
    rows_h, rows_v = [], []
    for lat in lats:
        acc_h = {m: dict(direct=0.0, sky=0.0) for m in DIFFUSE_METHODS}
        acc_v = {m: {k: 0.0 for k in ORIENTATIONS} for m in DIFFUSE_METHODS}
        for day in days:
            d = day.timetuple().tm_yday
            P = P_MONTHLY[day.month]
            g = cc.day_geometry(lat, d, dt_min=DT_MIN, true_solar_time=True, j0=J0)
            Idn = cc.direct_normal_bouguer(g, P)
            Ih_dir = Idn * g["sin_h"]
            for m in DIFFUSE_METHODS:
                Isky = cc.sky_horizontal(g, P, m)
                acc_h[m]["direct"] += Ih_dir.sum() * to_mj
                acc_h[m]["sky"] += Isky.sum() * to_mj
                for k, az in ORIENTATIONS.items():
                    acc_v[m][k] += cc.vertical_irradiance(g, Idn, Isky, az, rho=RHO).sum() * to_mj
        for m in DIFFUSE_METHODS:
            H = acc_h[m]["direct"] + acc_h[m]["sky"]
            n = len(days)
            rows_h.append(dict(lat=lat, method=m, days=n,
                               direct_horiz_MJ=acc_h[m]["direct"], sky_horiz_MJ=acc_h[m]["sky"],
                               global_horiz_MJ=H,
                               direct_horiz_MJ_per_day=acc_h[m]["direct"] / n,
                               sky_horiz_MJ_per_day=acc_h[m]["sky"] / n,
                               global_horiz_MJ_per_day=H / n,
                               sky_fraction=acc_h[m]["sky"] / H))
            r = dict(lat=lat, method=m, Top=1.0)
            r.update({k: acc_v[m][k] / H for k in ORIENTATIONS})
            rows_v.append(r)
    horiz, coef = pd.DataFrame(rows_h), pd.DataFrame(rows_v)

    tag = f"{PERIOD_START.replace('-', '')}-{PERIOD_END.replace('-', '')}"
    horiz.to_csv(f"{OUT_PREFIX}_horizontal_{tag}.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    coef.to_csv(f"{OUT_PREFIX}_orientation_coef_{tag}.csv", index=False, float_format="%.4f", encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(f"集計期間 {days[0]} 〜 {days[-1]}（{len(days)}日）, 緯度 {lats[0]}〜{lats[-1]}°N 刻み {LAT_STEP}°")
    print("\n水平面日射量（日平均, MJ/m2/日）")
    print(horiz.pivot_table(index="lat", columns="method",
                            values=["direct_horiz_MJ_per_day", "sky_horiz_MJ_per_day"]).round(2).to_string())
    print(f"\n方位係数（{BASE_METHOD}）")
    print(coef[coef.method == BASE_METHOD].set_index("lat")[["Top"] + list(ORIENTATIONS)].round(3).to_string())
    return horiz, coef


if __name__ == "__main__":
    run()
