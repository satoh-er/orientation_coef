# -*- coding: utf-8 -*-
"""
晴天日日射量の計算に共通して使う関数群

  太陽位置 : heat_load_calc（BRI-EES-House/heat_load_calc）の solar_position.py と同じ式
             （eq.1〜eq.14：平均近点離角・真近点離角・近日点と冬至点の角度から
               赤緯と均時差を求め、標準時・経度から時角を求める）
  大気外日射: 太陽定数 × 地球太陽間距離補正（真近点離角から算出）
  直達日射 : Bouguer式
  天空日射 : Berlage式 ／ 永田式 ／ Liu-Jordan式 ／ ASHRAE改訂晴天モデル（τモデル）
  鉛直面   : 直達は幾何計算、天空は等方性、地面反射は等方性

角度はすべて rad、日射は W/m2。
"""

import math
import numpy as np

# =============================================================================
# 太陽位置（heat_load_calc solar_position.py と同じ式）
# =============================================================================
LAMBDA_LOC_MER = math.radians(135.0)   # 標準子午線（eq.14）
YEAR_FOR_SOLAR = 1989                  # 太陽位置の計算に用いる年（heat_load_calc と同じ 1989 年）
D_AY = 365.2596                        # 近点年 [d]
DELTA_0 = math.radians(-23.4393)       # 北半球の冬至の日赤緯
ECC = 0.01671                          # 地球公転軌道の離心率（距離補正用）


def solar_orbit(d):
    """年通算日 d（1/1 = 1、整数）から 赤緯・均時差・真近点離角 を求める。

    heat_load_calc の eq.6〜eq.12 と同じ。
    Returns: delta [rad], e_t [rad], v [rad]
    """
    n = YEAR_FOR_SOLAR - 1968                                     # eq.12
    d_0 = 3.71 + 0.2596 * n - int((n + 3.0) / 4.0)                # eq.11
    m = 2 * math.pi * (d - d_0) / D_AY                            # eq.10
    eps = np.radians(12.3901 + 0.0172 * (n + m / (2 * math.pi)))  # eq.9
    v = m + np.radians(1.914 * np.sin(m) + 0.02 * np.sin(2 * m))  # eq.8
    e_t = (m - v) - np.arctan(0.043 * np.sin(2.0 * (v + eps))
                              / (1.0 - 0.043 * np.cos(2.0 * (v + eps))))   # eq.7
    delta = np.arcsin(np.cos(v + eps) * math.sin(DELTA_0))       # eq.6
    return delta, e_t, v


def distance_factor(v):
    """地球太陽間距離補正 (r0/r)^2（真近点離角 v から、楕円軌道の式）"""
    return ((1 + ECC * np.cos(v)) / (1 - ECC ** 2)) ** 2


def solar_position(phi, d, t_hours, lam=None, true_solar_time=True):
    """太陽高度 h と太陽方位角 a（南=0、西=正）を求める。

    Args:
        phi: 緯度 [rad]
        d: 年通算日（1/1 = 1）
        t_hours: 時刻 [h] の配列
        lam: 経度 [rad]（true_solar_time=False のとき使用）
        true_solar_time: True なら t_hours を真太陽時とみなす（緯度のみで評価する場合）。
                         False なら t_hours を日本標準時とし、heat_load_calc の eq.5 で時角を求める。
    Returns:
        h_sun [rad], a_sun [rad], sin_h, cos_h, sin_a, cos_a（いずれも配列）
    """
    delta, e_t, v = solar_orbit(d)
    if true_solar_time:
        omega = np.radians((t_hours - 12.0) * 15.0)
    else:
        omega = np.radians((t_hours - 12.0) * 15.0) + (lam - LAMBDA_LOC_MER) + e_t   # eq.5
    sin_h = np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.cos(omega)   # eq.4
    h_sun = np.arcsin(sin_h)
    cos_h = np.cos(h_sun)
    with np.errstate(invalid="ignore", divide="ignore"):
        sin_a = np.cos(delta) * np.sin(omega) / cos_h                                   # eq.3
        cos_a = (sin_h * np.sin(phi) - np.sin(delta)) / (cos_h * np.cos(phi))           # eq.2
    a_sun = np.arctan2(sin_a, cos_a)                                                    # eq.1
    return h_sun, a_sun, sin_h, cos_h, sin_a, cos_a


def day_geometry(lat_deg, d, dt_min=1.0, lon_deg=135.0, true_solar_time=True, j0=1361.0):
    """1日分の太陽位置（日の出〜日没、区間中央の時刻）と大気外法線面日射量をまとめて返す。"""
    t = np.arange(0.0, 24.0, dt_min / 60.0) + dt_min / 120.0
    h, a, sh, ch, sa, ca = solar_position(math.radians(lat_deg), d, t,
                                          lam=math.radians(lon_deg), true_solar_time=true_solar_time)
    up = sh > 0.0
    _, _, v = solar_orbit(d)
    return dict(t=t[up], sin_h=sh[up], cos_h=ch[up], sin_a=sa[up], cos_a=ca[up],
                I0=j0 * distance_factor(v), d=d, dt_min=dt_min, mask=up, t_all=t)

# =============================================================================
# 晴天日日射モデル
# =============================================================================
def direct_normal_bouguer(g, P):
    """法線面直達日射量 I_DN = I0 P^(1/sin h)"""
    return g["I0"] * P ** (1.0 / g["sin_h"])


def sky_horizontal(g, P, method):
    """水平面天空日射量（Bouguer式と組み合わせる式）"""
    sh, I0 = g["sin_h"], g["I0"]
    Idn = direct_normal_bouguer(g, P)
    if method == "Berlage":
        return 0.5 * I0 * sh * (1 - P ** (1 / sh)) / (1 - 1.4 * np.log(P))
    if method == "Nagata":
        return sh * (I0 - Idn) * (0.66 - 0.32 * sh) * (0.5 + (0.4 - 0.3 * P) * sh)
    if method == "Liu-Jordan":
        return I0 * sh * np.clip(0.271 - 0.294 * P ** (1 / sh), 0, None)
    raise ValueError(f"unknown diffuse method: {method}")


def ashrae_clear_sky(g, taub, taud, coef="2013"):
    """ASHRAE改訂晴天モデル（τモデル）：法線面直達、水平面拡散 [W/m2]

    大気外日射は ASHRAE の式 E0 = 1367{1 + 0.033 cos(360°(n-3)/365)} を用いる。
    coef: "2013"（2013/2017年版以降の係数、2025年版の表と組み合わせる）または "2009"
    """
    sh = g["sin_h"]
    beta = np.degrees(np.arcsin(sh))
    m = 1.0 / (sh + 0.50572 * (6.07995 + beta) ** -1.6364)        # Kasten-Young
    if coef == "2009":
        ab = 1.219 - 0.043 * taub - 0.151 * taud - 0.204 * taub * taud
        ad = 0.202 + 0.852 * taub - 0.007 * taud - 0.357 * taub * taud
    else:
        ab = 1.454 - 0.406 * taub - 0.268 * taud + 0.021 * taub * taud
        ad = 0.507 + 0.205 * taub - 0.080 * taud - 0.190 * taub * taud
    E0 = 1367.0 * (1 + 0.033 * math.cos(math.radians(360.0 * (g["d"] - 3) / 365.0)))
    return E0 * np.exp(-taub * m ** ab), E0 * np.exp(-taud * m ** ad)


def vertical_irradiance(g, Idn, Isky, az_deg, rho=0.1):
    """鉛直面（傾斜角90°）の全日射 [W/m2]：直達＋天空（等方性）＋地面反射（等方性）
    az_deg: 面の方位角 [deg]（南=0、西=+90、北=180、東=-90）
    """
    a = np.radians(az_deg)
    cos_theta = g["cos_h"] * (g["cos_a"] * np.cos(a) + g["sin_a"] * np.sin(a))
    beam = Idn * np.clip(cos_theta, 0, None)
    Ih = Idn * g["sin_h"] + Isky
    return beam + 0.5 * Isky + 0.5 * rho * Ih

# =============================================================================
# 大気透過率（暫定運用）
# 理科年表「大気透過率（12時）の月別平年値」(1991-2020)
# 札幌・館野・福岡・石垣島の4地点平均（南鳥島除く）、終日一定
# =============================================================================
P_MONTHLY = {1: 0.740, 2: 0.710, 3: 0.660, 4: 0.640, 5: 0.630, 6: 0.635,
             7: 0.6375, 8: 0.6425, 9: 0.6725, 10: 0.6975, 11: 0.7225, 12: 0.7425}
