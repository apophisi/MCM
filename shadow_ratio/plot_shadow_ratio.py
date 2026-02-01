
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import pandas as pd
import shadow_calculator as sc

FONTSIZE_TITLE = 24
FONTSIZE_LABEL = 24
FONTSIZE_LEGEND = 14
FONTSIZE_COLORBAR = 19
FONTSIZE_TICKS = 15
FONTSIZE_ANNOTATION = 15

# Define locations
# From filenames: 
# Miami: 25.78N, 80.19W -> Lat 25.78, Lon -80.19
# Helsinki: 60.17N, 24.94E -> Lat 60.17, Lon 24.94

locations = {
    "Miami": {"lat": 25.78, "lon": -80.19, "std_meridian": -75}, # UTC-5
    "Helsinki": {"lat": 60.17, "lon": 24.94, "std_meridian": 30}   # UTC+2
}

# Define test days
dates = {
    "Winter": datetime(2025, 1, 15),
    "Summer": datetime(2025, 7, 15)
}

# Define Geometry
# Window: 2m wide, 1.5m high
window_dims = {"a": 2.5, "b": 1.6}
# Shade: 0.3m overhang (h1), 0.3m side fins (h2), fins height (h=0.3)
shade_dims = {'h1': 0.1, 'h2': 0.2, 'h': 0.5}

def get_shadow_ratios(date, loc_params):
    lat = loc_params['lat']
    lon = loc_params['lon']
    # Use longitude as standard meridian to stick to local solar time for clearer "noon" centering, 
    # or use actual timezones. Let's use the provided standard meridians to be realistic about clock time.
    std = loc_params['std_meridian'] 
    
    # Generate time range for one day (0 to 23 hours)
    times = []
    ratios = []
    
    window_area = window_dims['a'] * window_dims['b']
    
    for hour in range(24):
        for minute in [0, 15, 30, 45]:
            dt = date + timedelta(hours=hour, minutes=minute)
            
            # Check solar elevation (Sun above horizon?)
            delta, omega = sc.solar_vector.calculate_solar_parameters(dt, lon, std)
            vec = sc.solar_vector.get_solar_unit_vector(np.radians(lat), delta, omega)
            
            # vec[2] is nz (vertical component). If > 0, sun is above horizon.
            if vec[2] <= 0:
                # Night time / Sun below horizon -> Force ratio to 1.0
                ratio = 1.0
            else:
                shadow_area = sc.calculate_shadow_area(dt, lon, std, lat, window_dims, shade_dims)
                ratio = shadow_area / window_area
                ratio = max(0.0, min(1.0, ratio))
            
            times.append(hour + minute/60.0)
            ratios.append(ratio)
            
    return times, ratios

fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

# Define styles for seasons since cities are now on separate plots
season_colors = {'Winter': 'blue', 'Summer': 'orange'}
season_styles = {'Winter': '--', 'Summer': '-'}

for idx, (city_name, loc_data) in enumerate(locations.items()):
    ax = axes[idx]
    
    for season, date in dates.items():
        times, ratios = get_shadow_ratios(date, loc_data)
        
        # Plot on the specific axis
        ax.plot(times, ratios, label=f"{season}", color=season_colors[season], linestyle=season_styles[season])

    ax.set_title(f"{city_name} (Lat: {loc_data['lat']}°)", fontsize=FONTSIZE_TITLE)
    ax.set_xlabel("Hour of Day", fontsize=FONTSIZE_LABEL)
    ax.tick_params(axis='both', which='major', labelsize=FONTSIZE_TICKS)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 1.1)
    ax.grid(True)
    ax.legend(fontsize=FONTSIZE_LEGEND, loc='lower right')

axes[0].set_ylabel("Direct Shadow Area Ratio", fontsize=FONTSIZE_LABEL)
plt.suptitle("Diurnal Variation of Shadow Ratio in Different Locations", fontsize=FONTSIZE_TITLE)
plt.tight_layout()

output_path = 'shadow_ratio_plot.pdf'
plt.savefig(output_path)
print(f"Plot saved to {output_path}")
