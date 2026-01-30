import numpy as np
from datetime import datetime

def get_solar_unit_vector(phi, delta, omega):
    """
    phi   : Latitude, rad
    delta : Declination, direct-latitude, rad
    omega : Hour angle, rad, noon=0, morning negative, afternoon positive
    
    Returns:
    np.array([nx, ny, nz]) : Unit vector in local coordinate system
    x: points south, y: points east, z: points zenith
    """
    
    nx = np.sin(phi) * np.cos(delta) * np.cos(omega) - np.cos(phi) * np.sin(delta)
    ny = -np.cos(delta) * np.sin(omega)
    nz = np.cos(phi) * np.cos(delta) * np.cos(omega) + np.sin(phi) * np.sin(delta)
    
    solar_vector = np.array([nx, ny, nz])
    
    norm = np.linalg.norm(solar_vector)
    if norm > 0:
        unit_vector = solar_vector / norm
    else:
        unit_vector = solar_vector
        
    return unit_vector


def calculate_solar_parameters(dt, longitude, std_meridian):
    """
    dt          : datetime obj
    longitude   : Longitude of observation point (degrees, positive east)
    std_meridian: Standard meridian of time zone (degrees, positive east, e.g., 120 for UTC+8)
    
    Returns:
    delta : Solar declination (radians)
    omega : Solar hour angle (radians)
    """
    day_of_year = dt.timetuple().tm_yday
    
    declination_deg = 23.45 * np.sin(np.radians(360 * (284 + day_of_year) / 365))
    delta = np.radians(declination_deg)
    
    B = np.radians((day_of_year - 81) * 360 / 365)
    E = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)
    
    local_time_hours = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    
    time_correction_minutes = (longitude - std_meridian) * 4
    
    solar_time_minutes = local_time_hours * 60 + time_correction_minutes + E
    solar_time_hours = solar_time_minutes / 60.0
    
    omega_deg = (solar_time_hours - 12) * 15
    omega = np.radians(omega_deg)
    
    return delta, omega

if __name__ == "__main__":
    test_date = datetime(2023, 6, 22, 11, 0, 0)
    lon = 120.0
    std_lon = 120.0
    
    d, w = calculate_solar_parameters(test_date, lon, std_lon)
    print(f"\n日期: {test_date}")
    print(f"赤纬 delta: {np.degrees(d):.2f}°")
    print(f"时角 omega: {np.degrees(w):.2f}°")
    
    test_lat = np.radians(39.9)
    vec = get_solar_unit_vector(test_lat, d, w)
    print(f"太阳向量: {vec}") # [0.26204288 0.24384869 0.93374051]
