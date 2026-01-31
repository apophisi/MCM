import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict


@dataclass
class RCParams:
    # Resistances (K/W)
    R_surf_out: float
    R_surf_in: float
    R_w: float
    R_glass: float

    # Capacitances (J/K)
    C_w: float
    C_a: float

    # Setpoints (degC)
    T_heat: float = 20.0
    T_cool: float = 26.0

    # Optional HVAC max power (W). None means ideal/unlimited.
    hvac_max_cool_W: float | None = None  # magnitude cap for cooling (positive number)
    hvac_max_heat_W: float | None = None  # cap for heating (positive number)


def rc_power(q_0, T_in, T_target, T_out, C=12, eta=0.32):
    T_in += 273.15
    T_target += 273.15
    T_out += 273.15
    delta_T = T_out - T_in
    T_in = (T_in + T_target) / 2
    if delta_T > 0 and q_0 < 0:
        return (delta_T + C) / (eta * T_in) * (-q_0)
    elif delta_T < 0 and q_0 > 0:
        return (-delta_T + C) / (eta * T_in - delta_T) * (q_0)
    else:
        return C * abs(q_0) / (eta * T_in)


def simulate_rc(
    params: RCParams,
    dt_s: float,
    n_steps: int,
    Tout_fn: Callable[[int], float],
    Qsolar_fn: Callable[[int], float],
    Qhuman_fn: Callable[[int], float],
    Qwalls_fn: Callable[[int], float],  # NEW
    hvac_mode: str = "thermostat_band",
    T0_in: float = 23.0,
    T0_w: float = 23.0,
    occupied_fn: Callable[[int], int] | None = None,   # NEW
    setback_heat: float | None = None,                 # NEW (e.g. 12.0)
    setback_cool: float | None = None,                 # NEW (e.g. 30.0)
    hysteresis_C: float = 0.5,                          # NEW (so you can tune)
) -> Dict[str, np.ndarray]:
    """
    hvac_mode:
      - "thermostat_band": thermostat with hysteresis to avoid short cycling
      - "off": HVAC=0 (free float)

    hysteresis_C:
      A half-band around setpoints.
      Example for cooling (T_cool=26, H=0.5):
        OFF -> COOL when Tin_free > 26.5
        COOL -> OFF when Tin_free < 25.5
      Heating (T_heat=20, H=0.5):
        OFF -> HEAT when Tin_free < 19.5
        HEAT -> OFF when Tin_free > 20.5
    """
    R_out_1 = params.R_surf_out
    R_out_2 = 0.5 * params.R_w
    R_out = R_out_1 + R_out_2
    R_in = 0.5 * params.R_w + params.R_surf_in

    Tin = np.zeros(n_steps)
    Tw = np.zeros(n_steps)
    Tout = np.zeros(n_steps)
    Qsolar = np.zeros(n_steps)
    Qhuman = np.zeros(n_steps)
    Qwalls = np.zeros(n_steps)
    Qhvac = np.zeros(n_steps)
    Whvac = np.zeros(n_steps)

    Tin[0] = T0_in
    Tw[0] = T0_w

    # hysteresis state:
    #   -1 = cooling ON
    #    0 = HVAC OFF
    #   +1 = heating ON
    hvac_state = 0
    H = float(hysteresis_C)

    for k in range(n_steps - 1):
        tout = float(Tout_fn(k))
        qsol = float(Qsolar_fn(k))
        qhum = float(Qhuman_fn(k))
        qwalls = float(Qwalls_fn(k))  # NEW

        Tout[k] = tout
        Qsolar[k] = qsol
        Qhuman[k] = qhum
        Qwalls[k] = qwalls  # NEW

        # Wall node derivative (Euler)
        dTw_dt = ((tout - Tw[k] - qwalls * R_out_2) / (R_out_1 + R_out_2) + qwalls + (Tin[k] - Tw[k]) / R_in) / params.C_w
        Tw_next = Tw[k] + dt_s * dTw_dt

        # Passive power into indoor air node (WITHOUT HVAC)
        passive_W = (Tw[k] - Tin[k]) / R_in + (tout - Tin[k]) / params.R_glass + qsol + qhum

        if hvac_mode == "off":
            q_hvac = 0.0
            w_hvac = 0.0
            Tin_next = Tin[k] + dt_s * (passive_W / params.C_a)

        elif hvac_mode == "thermostat_band":
            # Free-float next temperature if HVAC were OFF this step
            Tin_free = Tin[k] + dt_s * (passive_W / params.C_a)

            # -------- Occupancy gating (NEW) --------
            occ = 1
            if occupied_fn is not None:
                occ = int(occupied_fn(k))

            # If unoccupied: HVAC is OFF (or optional setback)
            if occ == 0:
                # Optional setback protection band
                if (setback_heat is None) and (setback_cool is None):
                    # fully OFF
                    hvac_state = 0
                    q_hvac = 0.0
                    w_hvac = 0.0
                    Tin_next = Tin_free
                else:
                    # Use setback band, defaulting to very wide if one side not provided
                    T_low  = float(setback_heat) if setback_heat is not None else -1e9
                    T_high = float(setback_cool) if setback_cool is not None else +1e9

                    # Update state based on setback thresholds (still with hysteresis)
                    if hvac_state == 0:
                        if Tin_free > T_high + H:
                            hvac_state = -1
                        elif Tin_free < T_low - H:
                            hvac_state = +1
                    elif hvac_state == -1 and Tin_free < T_high - H:
                        hvac_state = 0
                    elif hvac_state == +1 and Tin_free > T_low + H:
                        hvac_state = 0

                    # Apply according to state (target setback boundary)
                    if hvac_state == 0:
                        q_hvac = 0.0
                        w_hvac = 0.0
                        Tin_next = Tin_free
                    elif hvac_state == -1:
                        T_target = T_high
                        q_hvac = params.C_a * (T_target - Tin[k]) / dt_s - passive_W
                        w_hvac = rc_power(q_hvac, Tin[k], T_target, tout)
                        Tin_next = T_target
                    else:  # +1
                        T_target = T_low
                        q_hvac = params.C_a * (T_target - Tin[k]) / dt_s - passive_W
                        w_hvac = rc_power(q_hvac, Tin[k], T_target, tout)
                        Tin_next = T_target

            else:
                # -------- Occupied: normal comfort control (NEW) --------
                # Update state with hysteresis using COMFORT thresholds
                if hvac_state == 0:
                    if Tin_free > params.T_cool + H:
                        hvac_state = -1
                    elif Tin_free < params.T_heat - H:
                        hvac_state = +1
                elif hvac_state == -1 and Tin_free < params.T_cool - H:
                    hvac_state = 0
                elif hvac_state == +1 and Tin_free > params.T_heat + H:
                    hvac_state = 0

                # Apply control according to state (comfort targets)
                if hvac_state == 0:
                    q_hvac = 0.0
                    w_hvac = 0.0
                    Tin_next = Tin_free
                elif hvac_state == -1:
                    T_target = params.T_cool
                    q_hvac = params.C_a * (T_target - Tin[k]) / dt_s - passive_W
                    w_hvac = rc_power(q_hvac, Tin[k], T_target, tout)
                    Tin_next = T_target
                else:  # +1
                    T_target = params.T_heat
                    q_hvac = params.C_a * (T_target - Tin[k]) / dt_s - passive_W
                    w_hvac = rc_power(q_hvac, Tin[k], T_target, tout)
                    Tin_next = T_target

            # Optional power limits (keep your original caps behavior)
            if q_hvac < 0 and params.hvac_max_cool_W is not None:
                q_hvac = max(q_hvac, -params.hvac_max_cool_W)
                w_hvac = rc_power(q_hvac, Tin[k], T_target, tout)
                Tin_next = Tin[k] + dt_s * (passive_W + q_hvac) / params.C_a
            if q_hvac > 0 and params.hvac_max_heat_W is not None:
                q_hvac = min(q_hvac, params.hvac_max_heat_W)
                w_hvac = rc_power(q_hvac, Tin[k], T_target, tout)
                Tin_next = Tin[k] + dt_s * (passive_W + q_hvac) / params.C_a

        else:
            raise ValueError(f"Unknown hvac_mode: {hvac_mode}")

        Whvac[k] = w_hvac
        Qhvac[k] = q_hvac
        Tin[k + 1] = Tin_next
        Tw[k + 1] = Tw_next

    # last samples
    Tout[-1] = float(Tout_fn(n_steps - 1))
    Qsolar[-1] = float(Qsolar_fn(n_steps - 1))
    Qhuman[-1] = float(Qhuman_fn(n_steps - 1))
    Qhvac[-1] = Qhvac[-2]

    return {
        "Tin": Tin,
        "Tw": Tw,
        "Tout": Tout,
        "Qsolar": Qsolar,
        "Qhuman": Qhuman,
        "Qwalls": Qwalls,
        "Qhvac": Qhvac,
        "Whvac": Whvac,
        "R_out": np.array([R_out]),
        "R_in": np.array([R_in]),
        "dt_s": np.array([dt_s]),
    }


def integrate_energy_wh_trapz(power_W: np.ndarray, dt_s: float) -> float:
    """Trapezoidal integration of power (W) over time -> Wh."""
    # energy_J = ∫ P dt
    energy_J = np.trapezoid(power_W, dx=dt_s)
    return float(energy_J / 3600.0)


if __name__ == "__main__":
    p = RCParams(
        R_surf_out=0.002,
        R_surf_in=0.004,
        R_w=0.020,
        R_glass=0.008,
        C_w=2.0e7,
        C_a=2.0e6,
        T_heat=20.0,
        T_cool=26.0,
    )

    dt = 600.0
    n = int(24 * 3600 / dt)

    def Tout_fn(k: int) -> float:
        t = k * dt / 3600.0
        return 30.0 + 4.0 * np.sin(2 * np.pi * (t - 15) / 24.0)

    def Qsolar_fn(k: int) -> float:
        t = k * dt / 3600.0
        val = max(0.0, np.sin(np.pi * (t - 6) / 12.0))
        return 500.0 * val

    def Qhuman_fn(k: int) -> float:
        t = k * dt / 3600.0
        return 1000.0 if 8 <= t <= 18 else 0.0

    out = simulate_rc(p, dt, n, Tout_fn, Qsolar_fn, Qhuman_fn, hvac_mode="thermostat_band")

    print("Tin min/max:", out["Tin"].min(), out["Tin"].max())

    q = out["Qhvac"]
    heat_W = np.clip(q, 0.0, None)
    cool_W = np.clip(-q, 0.0, None)

    E_heat_Wh = integrate_energy_wh_trapz(heat_W, dt)
    E_cool_Wh = integrate_energy_wh_trapz(cool_W, dt)

    print("Heating Wh (trapz):", E_heat_Wh, "Cooling Wh (trapz):", E_cool_Wh)
