"""Fetch TODAY'S live ISRO Cartosat-3 TLE from CelesTrak and NASA JPL DE440s SPICE kernel."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import urllib.request
import numpy as np
import spiceypy as spice

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.constants import RAD2DEG, R_EARTH_EQ
from gnc_core.environment.orbit_propagator import Cartosat3SGP4Propagator
from gnc_core.environment.sun_and_targets import sun_position_eci_m
from gnc_core.math_utils.frames import datetime_to_jd, eci_to_ecef_pos_vel

CELESTRAK_CARTOSAT3_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR=44804&FORMAT=TLE"
NASA_SPICE_DE440S_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"


def main():
    json_path = PROJECT_ROOT / "data" / "isro_cartosat3_tle.json"
    cfg = json.loads(json_path.read_text(encoding="utf-8"))

    # 1. Fetch today's LIVE TLE for ISRO Cartosat-3 (NORAD 44804)
    print("1. Contacting CelesTrak NORAD server for LIVE ISRO Cartosat-3 (44804) TLE...")
    req = urllib.request.Request(CELESTRAK_CARTOSAT3_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        lines = [line.strip() for line in resp.read().decode("utf-8").splitlines() if line.strip()]

    tle1, tle2 = lines[-2], lines[-1]
    cfg["spacecraft"]["tle_line1"] = tle1
    cfg["spacecraft"]["tle_line2"] = tle2
    json_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"   Updated data/isro_cartosat3_tle.json with LIVE TLE:\n   {tle1}\n   {tle2}")

    # 2. Download NASA JPL DE440s SPICE Ephemeris Kernel (if not already downloaded)
    spice_dir = PROJECT_ROOT / "data" / "spice"
    spice_dir.mkdir(parents=True, exist_ok=True)
    bsp_path = spice_dir / "de440s.bsp"
    if not bsp_path.exists():
        print("\n2. Downloading official NASA JPL de440s.bsp SPICE kernel (~32 MB, one-time)...")
        urllib.request.urlretrieve(NASA_SPICE_DE440S_URL, bsp_path)
        print(f"   Saved NASA SPICE kernel -> {bsp_path}")
    else:
        print(f"\n2. NASA SPICE kernel already present -> {bsp_path}")

    spice.furnsh(str(bsp_path))

    # 3. Compute Cartosat-3's LIVE position right at this exact second!
    now_utc = datetime.now(timezone.utc)
    ist_tz = timezone(timedelta(hours=5, minutes=30))
    now_ist = now_utc.astimezone(ist_tz)
    jd_now = datetime_to_jd(now_utc)

    prop = Cartosat3SGP4Propagator.from_json(json_path)
    r_eci, v_eci = prop.propagate_jd(jd_now)
    r_ecef, _ = eci_to_ecef_pos_vel(r_eci, v_eci, jd_now)

    lon_deg = np.arctan2(r_ecef[1], r_ecef[0]) * RAD2DEG
    lat_deg = np.arcsin(r_ecef[2] / np.linalg.norm(r_ecef)) * RAD2DEG
    alt_km = (np.linalg.norm(r_eci) - R_EARTH_EQ) / 1e3
    sun_eci = sun_position_eci_m(jd_now)  # Automatically uses loaded NASA SPICE kernel!

    print("\n" + "=" * 68)
    print(f"LIVE ISRO CARTOSAT-3 TRACKER @ {now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}")
    print("=" * 68)
    print(f"Live Sub-Satellite Latitude  : {lat_deg:+.3f} deg")
    print(f"Live Sub-Satellite Longitude : {lon_deg:+.3f} deg")
    print(f"Live Orbital Altitude        : {alt_km:.2f} km")
    print(f"NASA SPICE Sun Distance      : {np.linalg.norm(sun_eci)/1e9:.3f} million km")
    print("=" * 68)


if __name__ == "__main__":
    main()