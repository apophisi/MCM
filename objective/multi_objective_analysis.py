import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Font config
FONTSIZE_TITLE = 24
FONTSIZE_LABEL = 24
FONTSIZE_LEGEND = 19
FONTSIZE_COLORBAR = 19
FONTSIZE_TICKS = 15
FONTSIZE_ANNOTATION = 15

def calculate_shading_annual_cost(a, b, h, h1, h2, material_type, interest_rate=0.04):
    """Calculate EAC for shading device."""
    
    # 1. Geometry
    area_top = a * h1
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
        return "Unknown Material"
    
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
        "total_area_m2": round(total_area, 2),
        "initial_cost": round(initial_construction_cost, 2),
        "annual_maintenance": round(annual_maintenance, 2),
        "lifespan": n,
        "EAC_annual_cost": round(eac, 2),
        "structural_penalty_factor": round(struct_multiplier, 2)
    }


plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def find_pareto_frontier(x, y, z=None):
    """Find Pareto frontier for 2D or 3D data."""
    pareto_mask = np.ones(len(x), dtype=bool)
    
    if z is None:
        # 2D optimization
        for i in range(len(x)):
            for j in range(len(x)):
                if i != j:
                    if (x[j] <= x[i]) and (y[j] <= y[i]) and ((x[j] < x[i]) or (y[j] < y[i])):
                        pareto_mask[i] = False
                        break
    else:
        # 3D optimization
        for i in range(len(x)):
            for j in range(len(x)):
                if i != j:
                    if (x[j] <= x[i]) and (y[j] <= y[i]) and (z[j] <= z[i]) and \
                       ((x[j] < x[i]) or (y[j] < y[i]) or (z[j] < z[i])):
                        pareto_mask[i] = False
                        break
    
    return pareto_mask

csv_files = ["new_Helsinki_sparse.csv", "new_Miami_sparse.csv"]

for csv_file in csv_files:
    csv_path = Path(csv_file)
    csv_name = csv_path.stem
    print(f"\nProcessing {csv_name}...")
    
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        continue

    df = pd.read_csv(csv_path)

    df['Total_energy'] = df['Heating_kWh_th'] + df['Cooling_kWh_th']

    # Calculate EAC - 3 objectives
    # Standard dims
    window_width_a = 1.5
    window_height_b = 1.8
    shading_material = 'aluminum'

    df['EAC'] = df.apply(
        lambda row: calculate_shading_annual_cost(
            a=window_width_a,
            b=window_height_b,
            h=row['h'],
            h1=row['h1'],
            h2=row['h2'],
            material_type=shading_material
        )['EAC_annual_cost'],
        axis=1
    )

    x = df['Total_energy'].values
    y = df['Lighting_ratio'].values
    z = df['EAC'].values

    # 2D Pareto
    pareto_mask_2d = find_pareto_frontier(x, y)
    pareto_indices_2d = np.where(pareto_mask_2d)[0]

    # 3D Pareto
    pareto_mask_3d = find_pareto_frontier(x, y, z)
    pareto_indices_3d = np.where(pareto_mask_3d)[0]

    correlation_energy_light = df['Total_energy'].corr(df['Lighting_ratio'])
    correlation_energy_eac = df['Total_energy'].corr(df['EAC'])
    correlation_light_eac = df['Lighting_ratio'].corr(df['EAC'])

    print(f"========== 2 Objectives ({csv_name}) ==========")
    print(f"Pareto Solutions: {len(pareto_indices_2d)} / {len(df)}")
    print(f"Energy-Lighting Corr: {correlation_energy_light:.4f}")
    print(f"\n========== 3 Objectives ({csv_name}) ==========")
    print(f"Pareto Solutions: {len(pareto_indices_3d)} / {len(df)}")
    print(f"Energy-Cost Corr: {correlation_energy_eac:.4f}")
    print(f"Lighting-Cost Corr: {correlation_light_eac:.4f}")

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 3 Objectives: Energy vs Lighting vs Cost
    scatter = ax.scatter(x, y, z, s=80, c=z, cmap='viridis', alpha=0.8, edgecolors='black', linewidth=0.5)
    ax.scatter(x[pareto_mask_3d], y[pareto_mask_3d], z[pareto_mask_3d], s=200, alpha=0.95, 
                label=f'Pareto Optimals (3D) - {len(pareto_indices_3d)} solutions', 
                c='red', marker='*', edgecolors='darkred', linewidth=2)

    cbar = plt.colorbar(scatter, ax=ax, label='EAC Annual Cost', pad=0.1)
    cbar.ax.tick_params(labelsize=FONTSIZE_TICKS)
    cbar.set_label('EAC Annual Cost', fontsize=FONTSIZE_COLORBAR, fontweight='bold')

    ax.set_xlabel('Total Energy (kWh)', fontsize=FONTSIZE_LABEL, fontweight='bold', labelpad=10)
    ax.set_ylabel('Lighting Ratio', fontsize=FONTSIZE_LABEL, fontweight='bold', labelpad=10)
    ax.set_zlabel('EAC Annual Cost', fontsize=FONTSIZE_LABEL, fontweight='bold', labelpad=10)

    ax.set_title(f'Pareto Frontier - 3 Objectives (Energy, Lighting, Cost)\n{"Helsinki" if "Helsinki" in csv_name else "Miami"}', fontsize=FONTSIZE_TITLE, fontweight='bold', pad=20)
    ax.legend(fontsize=FONTSIZE_LEGEND, loc='upper right', bbox_to_anchor=(1.1, 1))
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    fig.savefig(csv_path.parent / f"pareto_frontier_3d_{csv_name}.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    # plt.show()
    print(f"\n✓ Saved: pareto_frontier_3d_{csv_name}.pdf")

    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    z_norm = (z - z.min()) / (z.max() - z.min())

    # Weighted optimization: 50% Energy + 25% Lighting + 25% Cost
    w1, w2, w3 = 0.5, 0.25, 0.25
    label = "50% Energy + 25% Lighting + 25% Cost"

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    combined_score = w1 * x_norm + w2 * y_norm + w3 * z_norm
    scatter = ax.scatter(x, y, s=80, c=combined_score, cmap='RdYlGn_r', alpha=0.8, edgecolors='black', linewidth=0.5)

    best_idx = np.argmin(combined_score)
    ax.scatter(x[best_idx], y[best_idx], s=300, marker='*', c='red', 
              edgecolors='darkred', linewidth=2.5, zorder=5, label='Optimal Solution')

    # Details of optimal solution
    h1_val = df.iloc[best_idx]['h1']
    h2_val = df.iloc[best_idx]['h2']
    h_val = df.iloc[best_idx]['h']
    eac_val = df.iloc[best_idx]['EAC']
    energy_val = df.iloc[best_idx]['Total_energy']
    light_val = df.iloc[best_idx]['Lighting_ratio']

    ax.annotate(f'Optimal Design:\nh1={h1_val:.4f}m\nh2={h2_val:.4f}m\nh={h_val:.4f}m\n\nEnergy: {energy_val:.2f} kWh\nLighting: {light_val:.4f}\nEAC: {eac_val:.2f}',
                xy=(x[best_idx], y[best_idx]),
                xytext=(30, 30),
                textcoords='offset points',
                fontsize=FONTSIZE_ANNOTATION,
                bbox=dict(boxstyle='round,pad=0.8', facecolor='yellow', alpha=0.9, edgecolor='red', linewidth=2),
                arrowprops=dict(arrowstyle='->', lw=2.5, color='red', connectionstyle='arc3,rad=0.3'))


    cbar = plt.colorbar(scatter, ax=ax, label='Combined Score (lower is better)', pad=0.02)
    cbar.ax.tick_params(labelsize=FONTSIZE_TICKS)
    cbar.set_label('Combined Score (lower is better)', fontsize=FONTSIZE_COLORBAR, fontweight='bold')
    ax.set_xlabel('Total Energy (kWh)', fontsize=FONTSIZE_LABEL, fontweight='bold')
    ax.set_ylabel('Lighting Ratio', fontsize=FONTSIZE_LABEL, fontweight='bold')
    ax.set_title(f'{label}\n{"Helsinki" if "Helsinki" in csv_name else "Miami"}', fontsize=FONTSIZE_TITLE, fontweight='bold', pad=20)
    ax.legend(fontsize=FONTSIZE_LEGEND, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    fig.savefig(csv_path.parent / f"weighted_objective_{csv_name}.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nOptimal Solution Details ({csv_name}):")
    print(f"  h1 (Top): {h1_val:.4f} m")
    print(f"  h2 (Side): {h2_val:.4f} m")
    print(f"  h  (Side Height): {h_val:.4f} m")
    print(f"  Energy: {energy_val:.2f} kWh")
    print(f"  Lighting: {light_val:.4f}")
    print(f"  EAC: {eac_val:.2f} yuan")

    # Stats
    print(f"\n========== Data Range ({csv_name}) ==========")
    print(f"Energy: [{x.min():.2f}, {x.max():.2f}] kWh")
    print(f"Lighting: [{y.min():.4f}, {y.max():.4f}]")
    print(f"Cost: [{z.min():.2f}, {z.max():.2f}] yuan")
    print(f"\n========== Pareto Frontier Range (3D) ({csv_name}) ==========")
    print(f"Energy: [{x[pareto_mask_3d].min():.2f}, {x[pareto_mask_3d].max():.2f}] kWh")
    print(f"Lighting: [{y[pareto_mask_3d].min():.4f}, {y[pareto_mask_3d].max():.4f}]")
    print(f"Cost: [{z[pareto_mask_3d].min():.2f}, {z[pareto_mask_3d].max():.2f}] yuan")
