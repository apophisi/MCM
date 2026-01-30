# run_pipeline.py
import numpy as np
import pandas as pd
from datetime import datetime

import shadow_calculator as sc
from RC_simulator import RCParams, simulate_rc, integrate_energy_wh_trapz


def read_power_csv(csv_path: str) -> pd.DataFrame:
    # NASA POWER CSV: skip header block until "YEAR,"
    with open(csv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("YEAR,"):
            start = i
            break
    if start is None:
        raise RuntimeError("CSV里没找到 YEAR 表头行")
    df = pd.read_csv(csv_path, skiprows=start)
    return df


def build_weather_arrays(df: pd.DataFrame):
    # Build dt array
    dts = [
        datetime(int(r["YEAR"]), int(r["MO"]), int(r["DY"]), int(r["HR"]), 0, 0)
        for _, r in df.iterrows()
    ]
    dts = pd.to_datetime(dts)

    tout = df.get("T2M", np.nan).astype(float).to_numpy()
    dni = df.get("ALLSKY_SFC_SW_DNI", 0.0).astype(float).to_numpy()
    dhi = df.get("ALLSKY_SFC_SW_DIFF", 0.0).astype(float).to_numpy()

    # Handle missing values like -999
    valid = np.isfinite(tout) & (tout > -900)
    tout = tout[valid]
    dni = np.maximum(dni[valid], 0.0)
    dhi = np.maximum(dhi[valid], 0.0)
    dts = dts[valid]

    # Drop duplicate hours if any (your earlier run showed 8784 hours)
    series = pd.DataFrame({"dt": dts, "Tout": tout, "DNI": dni, "DHI": dhi})
    series = series.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)

    return (
        series["dt"].to_list(),
        series["Tout"].to_numpy(),
        series["DNI"].to_numpy(),
        series["DHI"].to_numpy(),
    )


def compute_solar_power_series(dt_list, dni_arr, dhi_arr, lat, lon, w_dims, s_dims):
    std_lon = lon  # IMPORTANT: your POWER file is LST; avoid double time correction
    power = np.zeros(len(dt_list), dtype=float)

    for k, dt in enumerate(dt_list):
        power[k] = sc.calculate_solar_power(
            dt, lon, std_lon, lat, w_dims, s_dims, float(dni_arr[k]), float(dhi_arr[k])
        )
    return power

def build_daily_hvac_mode(
    Tout_series: np.ndarray,
    steps_per_day: int,
    cool_on_above: float = 24.0,  # 日均外温 >= 24 => 当天制冷
    heat_on_below: float = 18.0,  # 日均外温 <= 18 => 当天制热
) -> np.ndarray:
    """
    Returns mode_per_step: array of {"cool","heat","off"} for each step.
    """
    n = len(Tout_series)
    n_days = int(np.ceil(n / steps_per_day))
    mode_per_step = np.empty(n, dtype=object)

    for d in range(n_days):
        s = d * steps_per_day
        e = min((d + 1) * steps_per_day, n)
        mean_tout = float(np.mean(Tout_series[s:e]))

        if mean_tout >= cool_on_above:
            mode = "cool"
        elif mean_tout <= heat_on_below:
            mode = "heat"
        else:
            mode = "off"

        mode_per_step[s:e] = mode

    return mode_per_step


def run_year(
    csv_path: str,
    lat: float,
    lon: float,
    w_dims: dict,
    s_dims: dict,
    shgc: float = 0.6,
):
    df = read_power_csv(csv_path)
    dt_list, tout_arr, dni_arr, dhi_arr = build_weather_arrays(df)

    power_arr = compute_solar_power_series(dt_list, dni_arr, dhi_arr, lat, lon, w_dims, s_dims)

    dt_s = 3600.0
    n_steps = len(dt_list)
    steps_per_day = 24
    
    mode_per_step = build_daily_hvac_mode(
        Tout_series=tout_arr,
        steps_per_day=steps_per_day,
        cool_on_above=24.0,
        heat_on_below=18.0
    )
    # --- RC params (you will tune these later) ---
    p = RCParams(
        R_surf_out=0.003,
        R_surf_in=0.004,
        R_w=0.020,
        R_glass=0.010,
        C_w=2.0e7,
        C_a=2.0e6,
        T_heat=20.0,
        T_cool=26.0,
    )

    def Tout_fn(k: int) -> float:
        return float(tout_arr[k])

    def Qsolar_fn(k: int) -> float:
        return float(power_arr[k] * shgc)

    def Qhuman_fn(k: int) -> float:
        hr = dt_list[k].hour
        return 1000.0 if 8 <= hr <= 18 else 0.0

    out = simulate_rc(p, dt_s, len(tout_arr), Tout_fn, Qsolar_fn, Qhuman_fn, mode_per_step, T0_in=23.0, T0_w=23.0)

    q = out["Qhvac"]
    heat_W = np.clip(q, 0.0, None)
    cool_W = np.clip(-q, 0.0, None)

    E_heat_Wh = integrate_energy_wh_trapz(heat_W, dt_s)
    E_cool_Wh = integrate_energy_wh_trapz(cool_W, dt_s)

    return {
        "n_hours": n_steps,
        "Tin_min": float(out["Tin"].min()),
        "Tin_max": float(out["Tin"].max()),
        "Heating_kWh": E_heat_Wh / 1000.0,
        "Cooling_kWh": E_cool_Wh / 1000.0,
    }


if __name__ == "__main__":
    # Helsinki example (match your file name)
    csv_path = r"../resources/POWER_Point_Hourly_20250101_20260101_060d17N_024d94E_LST.csv"
    lat, lon = 60.17, 24.94

    w_dims = {"a": 2.0, "b": 2.0}
    s_dims = {"h1": 0.5, "h2": 0.5, "h": 1.0}

    res = run_year(csv_path, lat, lon, w_dims, s_dims, shgc=0.6)
    print(res)
