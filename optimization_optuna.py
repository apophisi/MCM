import optuna
import pandas as pd
import numpy as np
import time
import os
import sys

# Ensure current directory is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from run_pipeline import evaluate_design, read_power_csv, RCParams

# --- Configuration ---
# Example: Miami
CSV_PATH = os.path.join(os.path.dirname(current_dir), "resources", "POWER_Point_Hourly_20250101_20260101_025d78N_080d19W_LST.csv")
LAT = 25.78
LON = -80.19

# Global weather data cache
_DF_WEATHER = None

def get_weather_data():
    global _DF_WEATHER
    if _DF_WEATHER is None:
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"Weather file not found at: {CSV_PATH}")
        print(f"Loading weather data from {CSV_PATH}...")
        _DF_WEATHER = read_power_csv(CSV_PATH)
    return _DF_WEATHER

def calculate_shading_annual_cost(a, b, h, h1, h2, material_type, interest_rate=0.04):
    """
    Calculate EAC (Equivalent Annual Cost) for shading device.
    Copied from objective/multi_objective_analysis.py to be standalone.
    """
    
    # 1. Geometry
    # Top overhang area = width(a) * depth(h1)
    area_top = a * h1
    # Side fins area = 2 * (height(h) * depth(h2))  
    area_sides = 2 * (h * h2)
    total_area = area_top + area_sides
    
    # Max overhang determines structural difficulty
    max_overhang = max(h1, h2)
    
    # 2. Material DB
    materials = {
        'aluminum': { # Light, corrosion-resistant
            'base_price': 1200, 
            'lifespan': 35, 
            'maint_cost': 10,
            'structural_sensitivity': 0.8, 
            'fixed_setup': 2000
        },
        'steel_glass': { # Heavy, fragile
            'base_price': 1000, 
            'lifespan': 20, 
            'maint_cost': 50,
            'structural_sensitivity': 1.5,
            'fixed_setup': 2500
        },
        'wood': { # Cheap, high maintenance
            'base_price': 600, 
            'lifespan': 8, 
            'maint_cost': 120,
            'structural_sensitivity': 0.5,
            'fixed_setup': 1000
        },
        'concrete': { # Heavy, durable
            'base_price': 800, 
            'lifespan': 60, 
            'maint_cost': 0,
            'structural_sensitivity': 2.0,
            'fixed_setup': 5000
        }
    }
    
    if material_type not in materials:
        # Fallback or error
        raise ValueError(f"Unknown material type: {material_type}")
    
    mat = materials[material_type]
    
    # 3. Nonlinear structural cost factor
    reference_length = 0.6
    if max_overhang > 0:
        struct_multiplier = 1 + mat['structural_sensitivity'] * ((max_overhang / reference_length) ** 1.8)
    else:
        struct_multiplier = 1.0
        
    # 4. CAPEX
    initial_construction_cost = (mat['base_price'] * total_area * struct_multiplier) + mat['fixed_setup']
    
    # 5. OPEX
    annual_maintenance = mat['maint_cost'] * total_area
    
    # 6. EAC
    n = mat['lifespan']
    r = interest_rate
    
    if r > 0:
        capital_recovery_factor = (r * (1 + r)**n) / ((1 + r)**n - 1)
        eac = initial_construction_cost * capital_recovery_factor + annual_maintenance
    else:
        eac = (initial_construction_cost / n) + annual_maintenance

    return {
        "material": material_type,
        "total_area_m2": total_area,
        "initial_cost": initial_construction_cost,
        "EAC_annual_cost": eac
    }

def objective(trial):
    """
    Optuna optimization objective.
    Formula: Energy/60 + Lighting_Ratio/1.1 + EAC/1400
    """
    df = get_weather_data()
    
    # --- 1. Suggest Parameters ---
    
    # Window Geometry
    # a (width): 1.5m to 4.0m
    a = trial.suggest_float("a", 1.5, 4.0)
    # b (height): 1.2m to 3.0m
    b = trial.suggest_float("b", 1.2, 3.0)
    
    # Orientation
    # Azimuth: -90 (East) to 90 (West), 0 is South
    azimuth = trial.suggest_float("azimuth", -60.0, 60.0)
    
    # Shading Devices (Overhang & Fins)
    # h1: Top overhang depth
    h1 = trial.suggest_float("h1", 0.05, 2.0)
    # h2: Side fin depth
    h2 = trial.suggest_float("h2", 0.05, 1.0)
    # h: Side fin drop height (vertical length)
    # Constraint: 0 <= h <= b. Optimize ratio h/b.
    h_ratio = trial.suggest_float("h_ratio", 0.0, 1.0)
    h = h_ratio * b
    
    # Material
    material_type = trial.suggest_categorical("material", ["aluminum", "steel_glass", "wood", "concrete"])
    
    # --- 2. Run Physical Simulation ---
    
    window_dims = {"a": a, "b": b}
    shade_dims  = {"h1": h1, "h2": h2, "h": h}
    
    # Standard RC parameters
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
    
    try:
        metrics = evaluate_design(
            df_weather=df,
            lat=LAT,
            lon=LON,
            window_dims=window_dims,
            shade_dims=shade_dims,
            rc_params=rc_params,
            dt_s=3600.0,  # Hourly step for speed
            shgc=0.6,
            school_hours=(8, 18),
            hvac_mode="thermostat_band",
            azimuth=azimuth
        )
    except Exception as e:
        raise e
    
    # --- 3. Calculate Cost (EAC) ---
    cost_info = calculate_shading_annual_cost(a, b, h, h1, h2, material_type, interest_rate=0.04)
    eac = cost_info["EAC_annual_cost"]
    
    # --- 4. Calculate Weighted Score ---
    # Formula: energy/60 + lighting ratio / 1.1 + EAC / 1400
    
    total_energy = metrics["Total_kWh_th"]
    lighting_ratio = metrics["Lighting_ratio"]
    
    term1 = total_energy / 60.0
    term2 = lighting_ratio / 1.1
    term3 = eac / 1400.0
    
    score = term1 + term2 + term3
    
    # --- 5. Log attributes for analysis ---
    trial.set_user_attr("Total_kWh", total_energy)
    trial.set_user_attr("Lighting_Ratio", lighting_ratio)
    trial.set_user_attr("EAC", eac)
    trial.set_user_attr("term_energy", term1)
    trial.set_user_attr("term_light", term2)
    trial.set_user_attr("term_cost", term3)
    trial.set_user_attr("h_calculated", h)
    
    return score

if __name__ == "__main__":
    # Ensure resources exist
    if not os.path.exists(CSV_PATH):
        print(f"Error: Weather file not found at {CSV_PATH}")
        sys.exit(1)
        
    print("Starting Optuna Optimization...")
    print(f"Objectives: Minimize (Energy/60 + Lighting/1.1 + EAC/1400)")
    
    # Create study
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42) # Fixed seed for reproducibility
    )
    
    # Optimize
    n_trials = 100
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # Results
    print("\nOptimization Finished!")
    print(f"Best Score: {study.best_value:.4f}")
    print("Best Parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
        
    best_trial = study.best_trial
    print("\nBest Trial Metrics:")
    print(f"  Total Energy:   {best_trial.user_attrs['Total_kWh']:.2f} kWh")
    print(f"  Lighting Ratio: {best_trial.user_attrs['Lighting_Ratio']:.2%}")
    print(f"  EAC Cost:       {best_trial.user_attrs['EAC']:.2f} CNY")
    
    print("\nTerm Breakdown:")
    print(f"  Energy Term: {best_trial.user_attrs['term_energy']:.4f}")
    print(f"  Light Term:  {best_trial.user_attrs['term_light']:.4f}")
    print(f"  Cost Term:   {best_trial.user_attrs['term_cost']:.4f}")

    # Save results
    df = study.trials_dataframe()
    out_csv = "optuna_optimization_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nAll trials saved to {out_csv}")
