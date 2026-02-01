import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import copy
import os
import sys

FONTSIZE_TITLE = 24
FONTSIZE_LABEL = 24
FONTSIZE_LEGEND = 19
FONTSIZE_COLORBAR = 19
FONTSIZE_TICKS = 15
FONTSIZE_ANNOTATION = 11

# Append current directory to path to allow imports if needed
sys.path.append(os.getcwd())

from run_pipeline import read_power_csv, evaluate_design
from RC_simulator import RCParams

# --- CONFIGURATION ---
MIA_WEATHER_PATH = r"..\resources\POWER_Point_Hourly_20250101_20260101_025d78N_080d19W_LST.csv"
HEL_WEATHER_PATH = r"..\resources\POWER_Point_Hourly_20250101_20260101_060d17N_024d94E_LST.csv"

# Locations Config
LOCATIONS = {
    "Miami": {
        "path": MIA_WEATHER_PATH,
        "lat": 25.78,
        "lon": -80.19
    },
    "Helsinki": {
        "path": HEL_WEATHER_PATH,
        "lat": 60.17,
        "lon": 24.94
    }
}

# Base Simulation Parameters
BASE_DT_S = 3600.0  # 1 hour steps
BASE_W_DIMS = {"a": 2.5, "b": 1.6}  # a=width, b=height
BASE_S_DIMS = {"h1": 0.5, "h2": 0.5, "h": 1.0} 
BASE_SHGC = 0.6

# Base RC Parameters
BASE_RC_PARAMS = RCParams(
    R_surf_out=0.0007,
    R_surf_in=0.0022,
    R_w=0.042,     # Wall Insulation
    R_glass=0.089, # Window Insulation
    C_w=2.0e7,     # Thermal Mass
    C_a=2.0e5,
    T_heat=20.0,
    T_cool=26.0,
    hvac_max_cool_W=None,
    hvac_max_heat_W=None,
)

# --- COST FUNCTION ---
def calculate_shading_annual_cost(a, b, h, h1, h2, material_type='aluminum', interest_rate=0.04):
    """Calculate EAC for shading device."""
    area_top = a * h1
    area_sides = 2 * (h * h2)
    total_area = area_top + area_sides
    max_overhang = max(h1, h2)
    
    materials = {
        'aluminum': {'base_price': 1200, 'lifespan': 35, 'maint_cost': 10, 'structural_sensitivity': 0.8, 'fixed_setup': 2000}
    }
    
    if material_type not in materials: return 0.0
    mat = materials[material_type]
    
    reference_length = 0.6
    if max_overhang > 0:
        struct_multiplier = 1 + mat['structural_sensitivity'] * ((max_overhang / reference_length) ** 1.8)
    else:
        struct_multiplier = 1.0
        
    initial_construction_cost = (mat['base_price'] * total_area * struct_multiplier) + mat['fixed_setup']
    annual_maintenance = mat['maint_cost'] * total_area
    
    n = mat['lifespan']
    r = interest_rate
    
    if r > 0:
        capital_recovery_factor = (r * (1 + r)**n) / ((1 + r)**n - 1)
        eac = initial_construction_cost * capital_recovery_factor + annual_maintenance
    else:
        eac = (initial_construction_cost / n) + annual_maintenance

    return eac

def run_evaluation_wrapper(rc_params, s_dims, shgc, w_dims, df_weather, lat, lon):
    """Helper to run simulation and cost calc."""
    try:
        sim_res = evaluate_design(
            df_weather=df_weather,
            lat=lat,
            lon=lon,
            window_dims=w_dims,
            shade_dims=s_dims,
            rc_params=rc_params,
            dt_s=BASE_DT_S,
            shgc=shgc,
            school_hours=(8, 18),
            hvac_mode="thermostat_band"
        )
        
        eac = calculate_shading_annual_cost(
            a=w_dims['a'],
            b=w_dims['b'],
            h=s_dims['h'],
            h1=s_dims['h1'],
            h2=s_dims['h2'],
            material_type='aluminum'
        )
        
        return {
            "Energy": sim_res["Total_kWh_th"],
            "Lighting": sim_res["Lighting_ratio"],
            "Cost": eac
        }
    except Exception as e:
        print(f"Err: {e}")
        return {k: 0.0 for k in ["Energy", "Lighting", "Cost"]}

def analyze_sensitivity(loc_name, category_name, params_config):
    """
    Run sensitivity analysis for a location and parameter category.
    params_config: list of dicts defining parameters and how to set them.
    """
    
    cfg = LOCATIONS[loc_name]
    if not os.path.exists(cfg["path"]):
        print(f"Skipping {loc_name}, file not found: {cfg['path']}")
        return pd.DataFrame()

    print(f"  > Loading weather for {loc_name}...")
    df_weather = read_power_csv(cfg["path"])
    
    # 1. Baseline
    base_res = run_evaluation_wrapper(BASE_RC_PARAMS, BASE_S_DIMS, BASE_SHGC, BASE_W_DIMS, df_weather, cfg["lat"], cfg["lon"])
    
    perturbation = 0.20
    results = []

    print(f"  > Analyzing {category_name} parameters...")
    for param in params_config:
        # Prepare objects for modification
        test_rc = copy.deepcopy(BASE_RC_PARAMS)
        test_s_dims = copy.deepcopy(BASE_S_DIMS)
        test_shgc = BASE_SHGC
        
        # Helper to apply value
        def apply_val(val, p_def):
            nonlocal test_rc, test_s_dims, test_shgc
            if p_def["obj"] == "s_dims":
                p_def["setter"](test_s_dims, val)
            elif p_def["obj"] == "rc_params":
                p_def["setter"](test_rc, val)
            elif p_def["obj"] == "shgc":
                test_shgc = val

        # Low (-20%)
        apply_val(param["base"] * (1 - perturbation), param)
        res_low = run_evaluation_wrapper(test_rc, test_s_dims, test_shgc, BASE_W_DIMS, df_weather, cfg["lat"], cfg["lon"])
        
        # High (+20%)
        # Reset first (apply_val modifies the shared 'test_*' vars, but we overwrite them anyway or create new? 
        # Actually create new copies to be safe for High run
        test_rc = copy.deepcopy(BASE_RC_PARAMS)
        test_s_dims = copy.deepcopy(BASE_S_DIMS)
        test_shgc = BASE_SHGC
        
        apply_val(param["base"] * (1 + perturbation), param)
        res_high = run_evaluation_wrapper(test_rc, test_s_dims, test_shgc, BASE_W_DIMS, df_weather, cfg["lat"], cfg["lon"])
        
        # Calculate impact %
        # Impact = (High - Low) / Baseline * 100 
        # (This shows the range of change relative to base)
        row = {"Parameter": param["name"]}
        for obj in ["Energy", "Lighting", "Cost"]:
            base_val = base_res[obj]
            diff = res_high[obj] - res_low[obj]
            pct = (diff / base_val * 100) if base_val != 0 else 0.0
            row[obj] = pct
            
        results.append(row)
        
    return pd.DataFrame(results)

def main():
    # --- Parameter Definitions ---
    
    # 1. Geometric
    geo_params = [
         {"name": "h1 (Overhang)", "base": BASE_S_DIMS["h1"], "setter": lambda d,v: d.update({"h1":v}), "obj": "s_dims"},
         {"name": "h2 (Fin Depth)", "base": BASE_S_DIMS["h2"], "setter": lambda d,v: d.update({"h2":v}), "obj": "s_dims"},
         {"name": "h (Fin Height)", "base": BASE_S_DIMS["h"], "setter": lambda d,v: d.update({"h":v}), "obj": "s_dims"},
    ]
    
    # 2. Thermodynamic
    therm_params = [
        {"name": "R (Wall)", "base": BASE_RC_PARAMS.R_w, "setter": lambda p,v: setattr(p, 'R_w', v), "obj": "rc_params"},
        {"name": "R (Win)", "base": BASE_RC_PARAMS.R_glass, "setter": lambda p,v: setattr(p, 'R_glass', v), "obj": "rc_params"},
        {"name": "C (Wall)", "base": BASE_RC_PARAMS.C_w, "setter": lambda p,v: setattr(p, 'C_w', v), "obj": "rc_params"},
    ]

    analysis_tasks = [
        ("Miami", "Geometric", geo_params),
        ("Miami", "Thermodynamic", therm_params),
        ("Helsinki", "Geometric", geo_params),
        ("Helsinki", "Thermodynamic", therm_params),
    ]

    # Run Analysis
    all_results = {}
    print("\nStarting Sensitivity Analysis...")
    for loc, cat, p_conf in analysis_tasks:
        key = f"{loc} - {cat}"
        print(f"Processing: {key}")
        df_res = analyze_sensitivity(loc, cat, p_conf)
        all_results[key] = df_res

    # --- Plotting ---
    print("\nGenerating Plots...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True)
    axes = axes.flatten() # 0,1,2,3

    for idx, (key, df) in enumerate(all_results.items()):
        ax = axes[idx]
        if df.empty:
            ax.text(0.5, 0.5, "No Data", ha='center')
            continue

        # Prepare bar chart
        x = np.arange(len(df["Parameter"]))
        width = 0.25
        
        is_thermo = "Thermodynamic" in key

        # For Geometric: Plot Energy, Lighting, Cost side-by-side
        # For Thermodynamic: Plot only Energy (centered)
        
        rects_to_label = []

        if is_thermo:
            r1 = ax.bar(x, df["Energy"], width, label='Energy', color='#e74c3c', alpha=0.8)
            rects_to_label.append(r1)
        else:
            r1 = ax.bar(x - width, df["Energy"], width, label='Energy', color='#e74c3c', alpha=0.8)
            r2 = ax.bar(x,        df["Lighting"], width, label='Lighting', color='#f1c40f', alpha=0.8)
            r3 = ax.bar(x + width, df["Cost"], width, label='Cost', color='#3498db', alpha=0.8)
            rects_to_label.extend([r1, r2, r3])
        
        # Add labels
        ax.set_title(key, fontsize=FONTSIZE_TITLE, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df["Parameter"], rotation=15, fontsize=FONTSIZE_TICKS)
        ax.tick_params(axis='y', labelsize=FONTSIZE_TICKS)
        ax.set_ylabel("Sensitivity (% Change)", fontsize=FONTSIZE_LABEL)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Add values on top of bars if significant
        for rects in rects_to_label:
            for rect in rects:
                height = rect.get_height()
                if abs(height) > 0.05: # Only label if > 0.05%
                    ax.annotate(f'{height:.1f}%',
                                xy=(rect.get_x() + rect.get_width() / 2, height),
                                xytext=(0, 3 if height > 0 else -12),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=FONTSIZE_ANNOTATION)

        # Legend (only add to first, or all?) 
        # Add to all for clarity since subplots are distinct
        ax.legend(fontsize=FONTSIZE_LEGEND)
        
        # Add zero line
        ax.axhline(0, color='black', linewidth=0.8)

    plt.suptitle("Sensitivity Analysis: Impact of +/- 20% Parameter Perturbation", fontsize=FONTSIZE_TITLE)
    
    # Save
    out_file = "sensitivity_analysis_combined.pdf"
    plt.savefig(out_file, dpi=150)
    print(f"✓ Saved plot to {out_file}")
    
    # Also print text summary
    for key, df in all_results.items():
        print(f"\n--- {key} ---")
        if not df.empty:
            print(df.to_string(index=False, float_format="%.2f"))

if __name__ == "__main__":
    main()
