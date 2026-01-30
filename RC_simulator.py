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


def simulate_rc(
    params: RCParams,
    dt_s: float,
    n_steps: int,
    Tout_fn: Callable[[int], float],
    Qsolar_fn: Callable[[int], float],
    Qhuman_fn: Callable[[int], float],
    hvac_mode: str = "thermostat_band",  # improved default
    T0_in: float = 23.0,
    T0_w: float = 23.0,
) -> Dict[str, np.ndarray]:
    """
    Improved thermostat:
      hvac_mode:
        - "thermostat_band": keep Tin within [T_heat, T_cool] each step exactly by solving q_hvac
        - "off": HVAC=0 (free float)
    """
    R_out = params.R_surf_out + 0.5 * params.R_w
    R_in = 0.5 * params.R_w + params.R_surf_in

    Tin = np.zeros(n_steps)
    Tw = np.zeros(n_steps)
    Tout = np.zeros(n_steps)
    Qsolar = np.zeros(n_steps)
    Qhuman = np.zeros(n_steps)
    Qhvac = np.zeros(n_steps)

    Tin[0] = T0_in
    Tw[0] = T0_w

    for k in range(n_steps - 1):
        tout = float(Tout_fn(k))
        qsol = float(Qsolar_fn(k))
        qhum = float(Qhuman_fn(k))

        Tout[k] = tout
        Qsolar[k] = qsol
        Qhuman[k] = qhum

        # Wall node derivative (depends on Tin, Tw, Tout)
        dTw_dt = ((tout - Tw[k]) / R_out + (Tin[k] - Tw[k]) / R_in) / params.C_w
        Tw_next = Tw[k] + dt_s * dTw_dt

        # Passive power into indoor air node (WITHOUT HVAC)
        passive_W = (Tw[k] - Tin[k]) / R_in + (tout - Tin[k]) / params.R_glass + qsol + qhum

        if hvac_mode == "off":
            q_hvac = 0.0
            dTin_dt = passive_W / params.C_a
            Tin_next = Tin[k] + dt_s * dTin_dt

        elif hvac_mode == "thermostat_band":
            # Free-float next temperature
            Tin_free = Tin[k] + dt_s * (passive_W / params.C_a)

            # If inside comfort band: no HVAC
            if params.T_heat <= Tin_free <= params.T_cool:
                q_hvac = 0.0
                Tin_next = Tin_free
            else:
                # Decide target: clamp to nearest boundary
                if Tin_free > params.T_cool:
                    T_target = params.T_cool  # cooling
                else:
                    T_target = params.T_heat  # heating

                # Solve for q_hvac such that Tin_next = T_target exactly (Euler-average over step)
                # Tin_next = Tin + dt*(passive_W + q_hvac)/Ca = T_target
                q_hvac = params.C_a * (T_target - Tin[k]) / dt_s - passive_W  # W
                Tin_next = T_target

                # Apply HVAC power limits if provided
                # Convention: q_hvac > 0 heating, q_hvac < 0 cooling
                if q_hvac < 0 and params.hvac_max_cool_W is not None:
                    q_hvac = max(q_hvac, -params.hvac_max_cool_W)
                    # with limited power, recompute Tin_next
                    Tin_next = Tin[k] + dt_s * (passive_W + q_hvac) / params.C_a

                if q_hvac > 0 and params.hvac_max_heat_W is not None:
                    q_hvac = min(q_hvac, params.hvac_max_heat_W)
                    Tin_next = Tin[k] + dt_s * (passive_W + q_hvac) / params.C_a

        else:
            raise ValueError(f"Unknown hvac_mode: {hvac_mode}")

        Qhvac[k] = q_hvac
        Tin[k + 1] = Tin_next
        Tw[k + 1] = Tw_next

    # last samples
    Tout[-1] = float(Tout_fn(n_steps - 1))
    Qsolar[-1] = float(Qsolar_fn(n_steps - 1))
    Qhuman[-1] = float(Qhuman_fn(n_steps - 1))
    Qhvac[-1] = Qhvac[-2]  # hold last for integration convenience

    return {
        "Tin": Tin,
        "Tw": Tw,
        "Tout": Tout,
        "Qsolar": Qsolar,
        "Qhuman": Qhuman,
        "Qhvac": Qhvac,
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
