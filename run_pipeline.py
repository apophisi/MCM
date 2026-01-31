# run_pipeline.py
import numpy as np
import pandas as pd
from datetime import datetime
import time

import shadow_calculator as sc
from shadow_calculator import calculate_shadow_area, calculate_solar_power
from RC_simulator import RCParams, simulate_rc, integrate_energy_wh_trapz


# -----------------------------
# 1) Read NASA POWER CSV
# -----------------------------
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
    return pd.read_csv(csv_path, skiprows=start)


def build_weather_arrays(df: pd.DataFrame):
    """
    Return:
      dt_list (list[datetime]),
      Tout_hourly (np.ndarray),
      DNI_hourly (np.ndarray),
      DHI_hourly (np.ndarray)
    """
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

    series = pd.DataFrame({"dt": dts, "Tout": tout, "DNI": dni, "DHI": dhi})
    series = series.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)

    return (
        series["dt"].tolist(),     # list[datetime]
        series["Tout"].to_numpy(dtype=float),
        series["DNI"].to_numpy(dtype=float),
        series["DHI"].to_numpy(dtype=float),
    )


# -----------------------------
# 2) Solar gain series (hourly)
# -----------------------------
def compute_solar_power_series(dt_list, dni_arr, dhi_arr, lat, lon, w_dims, s_dims):
    """
    Compute hourly transmitted solar power (W) through window for each dt.
    Note: POWER files are LST. We set std_lon = lon to avoid double correction.
    """
    std_lon = lon
    power = np.zeros(len(dt_list), dtype=float)

    for k, dt in enumerate(dt_list):
        power[k] = sc.calculate_solar_power(
            dt, lon, std_lon, lat, w_dims, s_dims, float(dni_arr[k]), float(dhi_arr[k])
        )
    return power

def compute_solar_power_walls_series(dt_list, dni_arr, dhi_arr, lat, lon, w_dims, s_dims):
    """
    Compute hourly transmitted solar power (W) through window for each dt.
    Note: POWER files are LST. We set std_lon = lon to avoid double correction.
    """
    std_lon = lon
    power = np.zeros(len(dt_list), dtype=float)

    for k, dt in enumerate(dt_list):
        power[k] = sc.calculate_solar_power_walls(
            dt, lon, std_lon, lat, w_dims, s_dims, float(dni_arr[k]), float(dhi_arr[k])
        )
    return power

# -----------------------------
# 3) Interpolate hourly arrays to dt_s step arrays
# -----------------------------
def interp_hourly_to_steps(hourly_arr: np.ndarray, dt_s: float) -> np.ndarray:
    """
    hourly_arr: length N_hours, sampled at 1-hour intervals
    dt_s: simulation time step seconds (e.g., 3600 or 600)
    return: length n_steps = N_hours*3600/dt_s
    """
    hourly_arr = np.asarray(hourly_arr, dtype=float)
    N_hours = len(hourly_arr)

    n_steps = int(N_hours * 3600 / dt_s)
    t_hour = np.arange(N_hours) * 3600.0
    t_step = np.arange(n_steps) * dt_s

    return np.interp(t_step, t_hour, hourly_arr)


def count_switches(Qhvac: np.ndarray) -> int:
    onoff = (Qhvac != 0.0)
    return int(np.sum(onoff[:-1] != onoff[1:]))


def calculate_lighting_hours(
    Qsolar_hourly: np.ndarray,
    dt_list: list,
    school_hours: tuple = (8, 18),
    solar_power_threshold_W: float = 120.0,
) -> dict:
    """
    Calculate artificial lighting requirement hours during school hours.
    
    Parameters:
    -----------
    Qsolar_hourly : np.ndarray
        Hourly transmitted solar power through window (W)
    dt_list : list[datetime]
        List of datetime objects for each hourly sample
    school_hours : tuple
        (start_hour, end_hour) for occupancy, e.g., (8, 18)
    solar_power_threshold_W : float
        Solar power threshold (W). If Q_solar < threshold, artificial lighting needed.
        Default 120 W corresponds to roughly 300-400 lux (sufficient daylight).
    
    Returns:
    --------
    dict with:
      - "lighting_hours": Total hours needing artificial lighting during school hours
      - "school_hours_total": Total school hours in year
      - "lighting_ratio": Fraction of school hours needing artificial lighting
    """
    school_start, school_end = school_hours
    lighting_hours = 0
    school_hours_total = 0
    
    for k, dt in enumerate(dt_list):
        hr = dt.hour
        if school_start <= hr < school_end:
            school_hours_total += 1
            q_solar = float(Qsolar_hourly[k])
            if q_solar < solar_power_threshold_W:
                lighting_hours += 1
    
    lighting_ratio = lighting_hours / school_hours_total if school_hours_total > 0 else 0.0
    
    return {
        "lighting_hours": int(lighting_hours),
        "school_hours_total": int(school_hours_total),
        "lighting_ratio": float(lighting_ratio),
    }


# -----------------------------
# 4) One-year simulation for ONE design
# -----------------------------
def run_year(
    csv_path: str,
    lat: float,
    lon: float,
    w_dims: dict,
    s_dims: dict,
    dt_s: float = 3600.0,      # set 600.0 for 10 min
    shgc: float = 0.6,
    school_hours=(8, 18),
):
    """
    Returns annual electric energy (kWh) for heating/cooling (using hvac_electric_power),
    plus Tin range, switches count, etc.
    """
    df = read_power_csv(csv_path)
    dt_list, Tout_hourly, DNI_hourly, DHI_hourly = build_weather_arrays(df)

    # solar transmitted power (W); optional SHGC scale
    Qsolar_hourly = compute_solar_power_series(dt_list, DNI_hourly, DHI_hourly, lat, lon, w_dims, s_dims) * float(shgc)
    Qwalls_hourly = compute_solar_power_walls_series(dt_list, DNI_hourly, DHI_hourly, lat, lon, None, None)

    # internal gains (W) hourly
    hours = np.array([dt.hour for dt in dt_list], dtype=int)
    Qhuman_hourly = np.where((hours >= school_hours[0]) & (hours < school_hours[1]), 800.0, 0.0).astype(float)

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

    # --- interpolate hourly -> step arrays ---
    Tout_step   = interp_hourly_to_steps(Tout_hourly, dt_s)
    Qsolar_step = interp_hourly_to_steps(Qsolar_hourly, dt_s)
    Qhuman_step = interp_hourly_to_steps(Qhuman_hourly, dt_s)
    Qwalls_step = interp_hourly_to_steps(Qwalls_hourly, dt_s)

    n_steps = len(Tout_step)
    print("simulated_days =", n_steps * dt_s / 3600.0 / 24.0)

    def Tout_fn(k): return float(Tout_step[k])
    def Qsolar_fn(k): return float(Qsolar_step[k])
    def Qhuman_fn(k): return float(Qhuman_step[k])
    def Qwalls_fn(k): return float(Qwalls_step[k])

    # Build an "occupied" function on step grid
    # Assume dt_list[0] is the first timestamp (hourly), and step k advances by dt_s seconds
    t0 = dt_list[0]

    def occupied_fn(k: int) -> int:
        dt_now = t0 + pd.Timedelta(seconds=float(k) * dt_s)
        hr = dt_now.hour
        # Weekday only? (Mon=0..Sun=6). If you want weekdays only, uncomment:
        # if dt_now.weekday() >= 5:
        #     return 0
        return 1 if (school_hours[0] <= hr < school_hours[1]) else 0


    out = simulate_rc(
        p, dt_s, n_steps,
        Tout_fn, Qsolar_fn, Qhuman_fn, Qwalls_fn,
        hvac_mode="thermostat_band",
        occupied_fn=occupied_fn,      # NEW
        setback_heat=None,            # 无人时完全关空调：None/None
        setback_cool=None,
        hysteresis_C=0.5,             #可以调 0.5~1.0
    )


    Tin = out["Tin"]
    Tout_used = out["Tout"]
    Qhvac = out["Qhvac"]
    Qwalls = out["Qwalls"]

    switches = count_switches(Qhvac)
    print("switches:", switches)

    # Convert thermal HVAC power -> electric power (W)
    W_elec = out["Whvac"]

    # Split heating / cooling electricity
    W_heat = np.where(Qhvac > 0, W_elec, 0.0)
    W_cool = np.where(Qhvac < 0, W_elec, 0.0)

    E_heat_Wh = integrate_energy_wh_trapz(W_heat, dt_s)
    E_cool_Wh = integrate_energy_wh_trapz(W_cool, dt_s)
    E_walls_Wh = integrate_energy_wh_trapz(Qwalls, dt_s)

    # Q_heat_kWh = integrate_energy_wh_trapz(np.where(Qhvac > 0, Qhvac, 0.0), dt_s) / 1000.0
    # Q_cool_kWh = integrate_energy_wh_trapz(np.where(Qhvac < 0, -Qhvac, 0.0), dt_s) / 1000.0
    # print(f"Thermal Heating: {Q_heat_kWh:.1f} kWh_th, Cooling: {Q_cool_kWh:.1f} kWh_th")

    return {
        "n_steps": int(n_steps),
        "dt_s": float(dt_s),
        "Tin_min": float(Tin.min()),
        "Tin_max": float(Tin.max()),
        "Heating_kWh": float(E_heat_Wh / 1000.0),
        "Cooling_kWh": float(E_cool_Wh / 1000.0),
        "Walls_kWh": float(E_walls_Wh / 1000.0),
        "switches": int(switches),
    }


# -----------------------------
# 5) Evaluate design for grid search (adds daylight proxy)
# -----------------------------
def evaluate_design(
    df_weather: pd.DataFrame,
    lat: float,
    lon: float,
    window_dims: dict,
    shade_dims: dict,
    rc_params: RCParams,
    dt_s: float = 3600.0,
    shgc: float = 0.6,
    school_hours=(8, 18),
    hvac_mode="thermostat_band",
):
    """
    Returns heating/cooling thermal loads (kWh_th) + daylight proxy.
    Now matches run_year behavior with SHGC scaling and occupancy logic.
    """
    # Build hourly arrays from df
    dt_list, Tout_hourly, DNI_hourly, DHI_hourly = build_weather_arrays(df_weather)

    # Hourly solar gain (W) - apply SHGC scaling
    Qsolar_hourly = compute_solar_power_series(dt_list, DNI_hourly, DHI_hourly, lat, lon, window_dims, shade_dims) * float(shgc)
    Qwalls_hourly = compute_solar_power_walls_series(dt_list, DNI_hourly, DHI_hourly, lat, lon, window_dims, shade_dims)

    # Hourly internal gains (W)
    hours = np.array([dt.hour for dt in dt_list], dtype=int)
    Qhuman_hourly = np.where((hours >= school_hours[0]) & (hours < school_hours[1]), 800.0, 0.0).astype(float)

    # Daylight proxy (hourly lit ratio during school hours)
    A_window = window_dims["a"] * window_dims["b"]
    lit_ratio_list = []
    std_lon = lon  # LST
    for dt in dt_list:
        hr = dt.hour
        if school_hours[0] <= hr < school_hours[1]:
            shadow_A = calculate_shadow_area(dt, lon, std_lon, lat, window_dims, shade_dims)
            shadow_A = float(np.clip(shadow_A, 0.0, A_window))
            lit_ratio_list.append((A_window - shadow_A) / A_window)
    daylight_ratio = float(np.mean(lit_ratio_list)) if lit_ratio_list else 1.0

    # Interpolate hourly -> dt_s steps
    Tout_step   = interp_hourly_to_steps(Tout_hourly, dt_s)
    Qsolar_step = interp_hourly_to_steps(Qsolar_hourly, dt_s)
    Qhuman_step = interp_hourly_to_steps(Qhuman_hourly, dt_s)
    Qwalls_step = interp_hourly_to_steps(Qwalls_hourly, dt_s)
    n_steps = len(Tout_step)

    def Tout_fn(k): return float(Tout_step[k])
    def Qsolar_fn(k): return float(Qsolar_step[k])
    def Qhuman_fn(k): return float(Qhuman_step[k])
    def Qwalls_fn(k): return float(Qwalls_step[k])

    # Build occupancy function matching run_year
    t0 = dt_list[0]
    def occupied_fn(k: int) -> int:
        dt_now = t0 + pd.Timedelta(seconds=float(k) * dt_s)
        hr = dt_now.hour
        return 1 if (school_hours[0] <= hr < school_hours[1]) else 0

    out = simulate_rc(
        rc_params,
        dt_s,
        n_steps,
        Tout_fn,
        Qsolar_fn,
        Qhuman_fn,
        Qwalls_fn,
        hvac_mode=hvac_mode,
        T0_in=23.0,
        T0_w=23.0,
        occupied_fn=occupied_fn,      # Add occupancy control
        setback_heat=None,            # Turn off HVAC when unoccupied
        setback_cool=None,
        hysteresis_C=0.5,
    )

    q = out["Qhvac"]
    W = out["Whvac"]
    # Split thermal heating/cooling
    q_heat = np.where(q > 0, q, 0.0)
    q_cool = np.where(q < 0, -q, 0.0)
    
    # Electric power (using HVAC efficiency model)
    w_heat = np.where(q > 0, W, 0.0)
    w_cool = np.where(q < 0, W, 0.0)

    # Integrate to get annual energy
    Heating_Wh = integrate_energy_wh_trapz(w_heat, dt_s)
    Cooling_Wh = integrate_energy_wh_trapz(w_cool, dt_s)

    # Calculate lighting requirement hours based on Q_solar
    lighting_metrics = calculate_lighting_hours(
        Qsolar_hourly,
        dt_list,
        school_hours=school_hours,
        solar_power_threshold_W=150.0,  # ~300-400 lux threshold
    )

    return {
        "h1": shade_dims["h1"],
        "h2": shade_dims["h2"],
        "h": shade_dims["h"],
        "Heating_kWh_th": float(Heating_Wh / 1000.0),
        "Cooling_kWh_th": float(Cooling_Wh / 1000.0),
        "Total_kWh_th": float((Heating_Wh + Cooling_Wh) / 1000.0),
        "Lighting_hours": int(lighting_metrics["lighting_hours"]),
        "Lighting_ratio": float(lighting_metrics["lighting_ratio"]),
        "Daylight_ratio": daylight_ratio,
        "Tin_min": float(out["Tin"].min()),
        "Tin_max": float(out["Tin"].max()),
    }


def grid_search(df_weather, lat, lon, dt_s: float = 3600.0):
    window_dims = {"a": 2.5, "b": 1.6}

    # Use consistent RC params with run_year
    rc_params = RCParams(
        R_surf_out=0.0007,
        R_surf_in=0.0022,
        R_w=0.042,
        R_glass=0.089,
        C_w=2.0e7,
        C_a=2.0e5,
        T_heat=20.0,
        T_cool=26.0,
        hvac_max_cool_W=None,
        hvac_max_heat_W=None,
    )

    results = []

    h1_list = np.linspace(0.6, 1.0, 9)    # step ≈ 0.05 m
    h2_list = np.linspace(0.2, 0.6, 9)
    h_list  = np.linspace(0.6, 1.2, 7)

    total = len(h1_list) * len(h2_list) * len(h_list)
    idx = 0
    t0 = time.time()

    for h1 in h1_list:
        for h2 in h2_list:
            for h in h_list:
                idx += 1
                shade_dims = {"h1": float(h1), "h2": float(h2), "h": float(h)}

                print(f"[{idx}/{total}] start design h1={h1:.2f}, h2={h2:.2f}, h={h:.2f}", flush=True)
                metrics = evaluate_design(
                    df_weather=df_weather,
                    lat=lat, lon=lon,
                    window_dims=window_dims,
                    shade_dims=shade_dims,
                    rc_params=rc_params,
                    dt_s=dt_s,
                    shgc=0.6,
                    school_hours=(8, 18),
                    hvac_mode="thermostat_band",
                )

                print(
                    f"[{idx}/{total}] done  Total_kWh={metrics['Total_kWh_th']:.2f}  "
                    f"Heat={metrics['Heating_kWh_th']:.2f}  Cool={metrics['Cooling_kWh_th']:.2f}  "
                    f"Light_ratio={metrics['Lighting_ratio']:.3f}",
                    flush=True
                )

                results.append(metrics)

    res_df = pd.DataFrame(results)

    # Filter by lighting requirement: prefer designs with lower lighting_ratio (less artificial lighting needed)
    # Threshold: lighting_ratio <= 0.4 means <= 40% of school hours need artificial lighting
    candidates = res_df[res_df["Lighting_ratio"] <= 0.4].copy()
    best = candidates.sort_values("Total_kWh_th").head(10)

    print("Top 10 (Lighting_ratio<=0.4) by Total_kWh_th:")
    print(best[["h1","h2","h","Heating_kWh_th","Cooling_kWh_th","Total_kWh_th","Lighting_hours","Lighting_ratio"]])

    res_df.to_csv("design_scan_results.csv", index=False)
    best.to_csv("design_top10.csv", index=False)

    return res_df


# -----------------------------
# 6) Main
# -----------------------------
if __name__ == "__main__":
    # Example: Miami (file name contains W -> longitude should be NEGATIVE)
    csv_path = r"..\resources\POWER_Point_Hourly_20250101_20260101_025d78N_080d19W_LST.csv"
    df = read_power_csv(csv_path)

    lat = 25.78
    lon = -80.19

    w_dims = {"a": 2.0, "b": 2.0}
    s_dims = {"h1": 0.5, "h2": 0.5, "h": 1.0}

    # 1) one-run sanity check
    res = run_year(csv_path, lat, lon, w_dims, s_dims, dt_s=600.0, shgc=0.6)
    print(res)

    # 2) grid search (optional)
    # grid_search(df, lat, lon, dt_s=600.0)
