
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
import solar_vector
import pandas as pd
from datetime import datetime

def calculate_shadow_area(dt, longitude, std_meridian, latitude_deg, window_dims, shade_dims, azimuth=0.0):
    """
    Calculates the shadow area on a window from overhang and side fins.
    
    Parameters:
    dt           : datetime object
    longitude    : Observer longitude (deg)
    std_meridian : Time zone meridian (deg)
    latitude_deg : Observer latitude (deg)
    window_dims  : dict {'a': width, 'b': height}
    shade_dims   : dict {'h1': top_protrusion, 'h2': side_protrusion, 'h': side_drop_height}
    azimuth      : Window azimuth (deg), 0=South, 90=West, -90=East
    
    Returns:
    float : Shadow area in square units
    """
    
    delta, omega = solar_vector.calculate_solar_parameters(dt, longitude, std_meridian)
    latitude_rad = np.radians(latitude_deg)
    
    vec = solar_vector.get_solar_unit_vector(latitude_rad, delta, omega)
    nx, ny, nz = vec[0], vec[1], vec[2]
    
    # Rotate solar vector to window local frame
    # Global X=South, Y=East. Azimuth gamma from South to West.
    # N (Window Normal) = (cos(g), -sin(g), 0)
    # U (Window Horizon) = (sin(g), cos(g), 0) - Points "Left" if looking out (East for South window)
    
    gamma = np.radians(azimuth)
    Sx = nx * np.cos(gamma) - ny * np.sin(gamma)
    Sy = nx * np.sin(gamma) + ny * np.cos(gamma)
    Sz = nz
    
    a = window_dims['a']
    b = window_dims['b']
    
    if Sx <= 1e-4:
        return a * b
        
    k_y = Sy / Sx
    k_z = Sz / Sx
    
    h1 = shade_dims['h1'] # Top protrusion
    h2 = shade_dims['h2'] # Side protrusion
    h  = shade_dims['h']  # Side drop height
    
    window_poly = box(0, 0, a, b)
    
    shadow_polys = []
    
    # --- Top Panel Shadow ---
    # Top panel extension is h1
    # Rectangle at z=b, x=[0, h1], y=[0, a]
    # Projects to: y_s = y - x*ky, z_s = b - x*kz
    # Corners mapping:
    # (x=0, y=0) -> (0, b)
    # (x=0, y=a) -> (a, b)
    # (x=h1, y=a) -> (a - h1*k_y, b - h1*k_z)
    # (x=h1, y=0) -> (-h1*k_y, b - h1*k_z)
    p_top = Polygon([
        (0, b),
        (a, b),
        (a - h1*k_y, b - h1*k_z),
        (-h1*k_y, b - h1*k_z)
    ])
    shadow_polys.append(p_top)
    
    # --- Side Panel Shadows ---
    # Side panel extension is h2
    
    # Panel 1: At y=0 (West side in user coords, since y is East).
    # Casts shadow if Sun is in West (Sy < 0, so ny < 0).
    # Math: y_s = 0 - x*ky = -x*ky. 
    # If ky < 0, -x*ky is positive (on window).
    if k_y < -1e-6:
        # y=0 plane. z from [b-h, b], x from [0, h2]
        # (x=0, z=b) -> (0, b)
        # (x=0, z=b-h) -> (0, b-h)
        # (x=h2, z=b-h) -> (-h2*k_y, b-h - h2*k_z)
        # (x=h2, z=b) -> (-h2*k_y, b - h2*k_z)
        p_side_west = Polygon([
            (0, b),
            (0, b-h),
            (-h2*k_y, b - h - h2*k_z),
            (-h2*k_y, b - h2*k_z)
        ])
        shadow_polys.append(p_side_west)
        
    # Panel 2: At y=a (East side in user coords).
    # Casts shadow if Sun is in East (Sy > 0, so ky > 0).
    # Math: y_s = a - x*ky.
    # If ky > 0, a - x*ky < a (towards window center).
    if k_y > 1e-6:
        # y=a plane.
        # (x=0, z=b) -> (a, b)
        # (x=0, z=b-h) -> (a, b-h)
        # (x=h2, z=b-h) -> (a - h2*k_y, b - h - h2*k_z)
        # (x=h2, z=b) -> (a - h2*k_y, b - h2*k_z)
        p_side_east = Polygon([
            (a, b),
            (a, b-h),
            (a - h2*k_y, b - h - h2*k_z),
            (a - h2*k_y, b - h2*k_z)
        ])
        shadow_polys.append(p_side_east)
        
    # --- Intersect and Area ---
    if not shadow_polys:
        return 0.0
        
    combined_shadow = unary_union(shadow_polys)
    final_shadow = combined_shadow.intersection(window_poly)
    
    return final_shadow.area

def get_f_perp_common_edge(L, W1, W2):
    """
    Calculates view factor F_12 between two perpendicular rectangles sharing a common edge L.
    Surface 1: dimensions L, W1
    Surface 2: dimensions L, W2
    Returns F_12 (fraction of energy from 1 that hits 2)
    Using Howell's formula.
    """
    if L <= 1e-9 or W1 <= 1e-9 or W2 <= 1e-9:
        return 0.0
        
    H = W2 / L
    W = W1 / L
    
    H2 = H*H
    W2 = W*W
    HW2 = H2 + W2
    sum_sq = 1 + HW2
    
    t1 = (1 + H2) * (1 + W2) / sum_sq
    t2 = (W2 * sum_sq) / ((1 + W2) * HW2)
    t3 = (H2 * sum_sq) / ((1 + H2) * HW2)
    
    ln_term = np.log( t1 * (t2 ** W2) * (t3 ** H2) )
    
    trig_term = W * np.arctan(1/W) + H * np.arctan(1/H) - np.sqrt(HW2) * np.arctan(1/np.sqrt(HW2))
    
    F = (1 / (np.pi * W)) * (0.25 * ln_term + trig_term)
    return F

def calculate_view_factor_sky(window_dims, shade_dims):
    """
    Calculates the sky view factor (fraction of sky visible) for a vertical window
    obstructed by overhang and side fins using exact configuration factors for perpendicular rectangles.
    
    F_sky = 0.5 - F_window_overhang - F_window_fins
    """
    a = window_dims['a'] 
    b = window_dims['b'] 
    
    h1 = shade_dims['h1'] 
    h2 = shade_dims['h2'] 
    h  = shade_dims['h']
    
    f_overhang = get_f_perp_common_edge(a, b, h1)
    
    if h > 1e-6:        
        f_top_to_fin = get_f_perp_common_edge(h, a, h2)
        f_fin_weighted = f_top_to_fin * (h / b)
    else:
        f_fin_weighted = 0.0
        
    f_total_fins = 2 * f_fin_weighted
    
    f_total_obstruction = f_overhang + f_total_fins
    
    f_sky = 0.5 - f_total_obstruction
    
    if f_sky < 0.0: f_sky = 0.0
    
    return f_sky

def calculate_solar_power_walls(dt, longitude, std_meridian, latitude_deg, window_dims, shade_dims, I_direct_normal, I_diffuse_horizontal, azimuth=0.0):
    walls_total_area = 20
    alpha = 0.4
    
    delta, omega = solar_vector.calculate_solar_parameters(dt, longitude, std_meridian)
    latitude_rad = np.radians(latitude_deg)
    vec = solar_vector.get_solar_unit_vector(latitude_rad, delta, omega)
    
    # Rotate (global X=South, Y=East)
    nx, ny = vec[0], vec[1]
    gamma = np.radians(azimuth)
    
    # Normal component in local frame
    cos_theta = nx * np.cos(gamma) - ny * np.sin(gamma)
    
    if cos_theta < 0: cos_theta = 0 
    P_direct = I_direct_normal * cos_theta * walls_total_area * alpha
    P_diffuse = I_diffuse_horizontal * walls_total_area * alpha
    return P_direct + P_diffuse

def calculate_solar_power(dt, longitude, std_meridian, latitude_deg, window_dims, shade_dims, I_direct_normal, I_diffuse_horizontal, azimuth=0.0):
    """
    Calculates total solar power transmitted through the window.
    
    Parameters:
    ... same as above ...
    I_direct_normal    : Direct Normal Irradiance (DNI) W/m^2
    I_diffuse_horizontal : Diffuse Horizontal Irradiance (DHI) W/m^2
    azimuth            : Window azimuth (deg)
    
    Returns:
    total_power (W)
    """
    
    # 1. Direct Solar Power
    # Calculate shadow area
    shadow_area = calculate_shadow_area(dt, longitude, std_meridian, latitude_deg, window_dims, shade_dims, azimuth=azimuth)
    
    window_total_area = window_dims['a'] * window_dims['b']
    lit_area = window_total_area - shadow_area
    if lit_area < 0: lit_area = 0
    
    # Incidence Angle Cosine
    delta, omega = solar_vector.calculate_solar_parameters(dt, longitude, std_meridian)
    latitude_rad = np.radians(latitude_deg)
    vec = solar_vector.get_solar_unit_vector(latitude_rad, delta, omega)
    
    nx, ny = vec[0], vec[1]
    gamma = np.radians(azimuth)
    cos_theta = nx * np.cos(gamma) - ny * np.sin(gamma)
    
    if cos_theta < 0: cos_theta = 0 # Sun is behind wall
    
    # Verify: If Sun is South (noon), vec[0] is max positive. Correct.
    
    P_direct = I_direct_normal * cos_theta * lit_area
    
    # 2. Diffuse Solar Power
    # Isotropic Sky Model: I_diffuse_surface = I_diffuse_horizontal * F_sky
    # F_sky is View Factor from Window to Sky.
    # For a vertical wall, F_surface_sky = 0.5.
    # But we have shades obstructing the sky.
    
    F_sky = calculate_view_factor_sky(window_dims, shade_dims)
    
    # Area for diffuse is total window area (diffuse comes from all directions, shades block angles, not "spots" exactly in this simplified model)
    # More accurately: The view factor accounts for the reduction for the whole surface.
    P_diffuse = I_diffuse_horizontal * F_sky * window_total_area
    
    # 3. Ground Reflected Power (Optional, usually I_global_horiz * albedo * F_ground)
    # For now, ignoring or assuming included in diffuse parameter context if simple.
    # Let's simple add just Direct + Diffuse Sky
    
    return P_direct + P_diffuse

if __name__ == "__main__":
    csv_path = r"../resources/POWER_Point_Hourly_20250101_20260101_060d17N_024d94E_LST.csv"

    # --- read NASA POWER CSV (skip header block) ---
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

    # --- location: use the SAME as the CSV point ---
    # filename: 60.17N, 24.94E (Helsinki)
    lat = 60.17
    lon = 24.94
    std_lon = lon

    # window / shading geometry
    w_dims = {'a': 2.0, 'b': 2.0}
    s_dims = {'h1': 0.5, 'h2': 0.5, 'h': 1.0}

    # store results
    dt_list = []
    shadow_list = []
    power_list = []
    tout_list = []

    # --- loop over all hours ---
    for _, row in df.iterrows():
        year = int(row["YEAR"])
        mo   = int(row["MO"])
        dy   = int(row["DY"])
        hr   = int(row["HR"])

        dt = datetime(year, mo, dy, hr, 0, 0)

        # weather fields
        dni = float(row.get("ALLSKY_SFC_SW_DNI", 0.0))
        dhi = float(row.get("ALLSKY_SFC_SW_DIFF", 0.0))
        tout = float(row.get("T2M", np.nan))

        # handle missing values (-999 etc.)
        if not np.isfinite(tout) or tout < -900: 
            continue
        if dni < 0: dni = 0.0
        if dhi < 0: dhi = 0.0

        shadow_area = calculate_shadow_area(dt, lon, std_lon, lat, w_dims, s_dims)
        power = calculate_solar_power(dt, lon, std_lon, lat, w_dims, s_dims, dni, dhi)

        dt_list.append(dt)
        shadow_list.append(shadow_area)
        power_list.append(power)
        tout_list.append(tout)

    shadow_arr = np.array(shadow_list)
    power_arr = np.array(power_list)
    tout_arr = np.array(tout_list)

    print("hours used:", len(power_arr))
    print("shadow area min/max:", shadow_arr.min(), shadow_arr.max())
    print("solar power  min/max:", power_arr.min(), power_arr.max())
    print("Tout         min/max:", tout_arr.min(), tout_arr.max())

    # quick check: show a single day peak
    idx_max = int(np.argmax(power_arr))
    print("max power at:", dt_list[idx_max], "P=", power_arr[idx_max], "W", "shadow=", shadow_arr[idx_max])
