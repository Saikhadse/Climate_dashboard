"""
Phase 1: Data Engineering — REAL DATA VERSION
Climate Crisis Dashboard
─────────────────────────────────────────────────
Fetches real data from:
  - NASA GISTEMP   → Global temperature anomaly
  - NOAA           → CO2 concentration (Mauna Loa)
  - Our World Data → Sea level rise (CSIRO)
  - Our World Data → Natural disasters (EM-DAT)

Run: python data/generate_data.py
Output: saves CSVs to data/ folder
"""

import pandas as pd
import numpy as np
import requests
import io
import os

os.makedirs("data", exist_ok=True)

# ══════════════════════════════════════════════════════
# 1. NASA GISTEMP — Global Temperature Anomaly
#    Source: https://data.giss.nasa.gov/gistemp/
# ══════════════════════════════════════════════════════
def fetch_temperature():
    print("🌡️  Fetching NASA GISTEMP temperature data...")
    url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), skiprows=1, na_values="***")
        df = df[["Year", "J-D"]].rename(columns={"J-D": "Temp_Anomaly_C"})
        df = df.dropna()
        df["Year"] = df["Year"].astype(int)
        df["Temp_Anomaly_C"] = df["Temp_Anomaly_C"].astype(float)
        df = df.sort_values("Year").reset_index(drop=True)
        df["5yr_Smoothed"] = df["Temp_Anomaly_C"].rolling(5, center=True).mean().round(3)
        df["Temp_Anomaly_C"] = df["Temp_Anomaly_C"].round(3)
        df.to_csv("data/temperature.csv", index=False)
        print(f"   ✅ Saved temperature.csv — {len(df)} rows ({df['Year'].min()}–{df['Year'].max()})")
        return df
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        print("   ⚠️  Falling back to synthetic data...")
        return _synthetic_temperature()


# ══════════════════════════════════════════════════════
# 2. NOAA — CO2 Concentration (Mauna Loa Keeling Curve)
#    Source: https://gml.noaa.gov/ccgg/trends/
# ══════════════════════════════════════════════════════
def fetch_co2():
    print("💨  Fetching NOAA CO2 data (Mauna Loa)...")
    url = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_mlo.csv"
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), comment="#", header=0,
                         names=["Year", "CO2_ppm", "Uncertainty"])
        df = df[["Year", "CO2_ppm"]].dropna()
        df["Year"] = df["Year"].astype(int)
        df["CO2_ppm"] = df["CO2_ppm"].astype(float).round(2)
        df = df.sort_values("Year").reset_index(drop=True)
        df["CO2_Annual_Increase"] = df["CO2_ppm"].diff().round(2)
        df.to_csv("data/co2.csv", index=False)
        print(f"   ✅ Saved co2.csv — {len(df)} rows ({df['Year'].min()}–{df['Year'].max()})")
        return df
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        print("   ⚠️  Falling back to synthetic data...")
        return _synthetic_co2()


# ══════════════════════════════════════════════════════
# 3. Our World in Data — Sea Level Rise (CSIRO)
#    Source: https://ourworldindata.org/sea-level-rise
# ══════════════════════════════════════════════════════
def fetch_sea_level():
    print("🌊  Fetching sea level data (OWID/CSIRO)...")
    url = "https://raw.githubusercontent.com/owid/owid-datasets/master/datasets/Sea%20levels%20-%20CSIRO%202015%20and%20Church%20%26%20White%202011/Sea%20levels%20-%20CSIRO%202015%20and%20Church%20%26%20White%202011.csv"
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        if "Entity" in df.columns:
            df = df[df["Entity"].str.lower().str.contains("world", na=False)]
        year_col  = [c for c in df.columns if "year" in c.lower()][0]
        level_col = [c for c in df.columns if "level" in c.lower() or "sea" in c.lower()][1 if "Entity" in df.columns else 0]
        df = df[[year_col, level_col]].rename(columns={year_col: "Year", level_col: "Sea_Level_mm"}).dropna()
        df["Year"] = df["Year"].astype(int)
        df["Sea_Level_mm"] = df["Sea_Level_mm"].astype(float).round(1)
        df = df.sort_values("Year").reset_index(drop=True)
        df["Sea_Level_Smoothed"] = df["Sea_Level_mm"].rolling(5, center=True).mean().round(1)
        df.to_csv("data/sea_level.csv", index=False)
        print(f"   ✅ Saved sea_level.csv — {len(df)} rows ({df['Year'].min()}–{df['Year'].max()})")
        return df
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        print("   ⚠️  Falling back to synthetic data...")
        return _synthetic_sea_level()


# ══════════════════════════════════════════════════════
# 4. Our World in Data — Natural Disasters (EM-DAT)
#    Source: https://ourworldindata.org/natural-disasters
# ══════════════════════════════════════════════════════
def fetch_disasters():
    print("🌪️  Fetching natural disaster data (OWID/EM-DAT)...")
    url = "https://raw.githubusercontent.com/owid/owid-datasets/master/datasets/Natural%20disasters%20from%20EMDAT%20-%20EMDAT%20(2022)/Natural%20disasters%20from%20EMDAT%20-%20EMDAT%20(2022).csv"
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        if "Entity" in df.columns:
            df = df[df["Entity"].str.lower() == "world"].copy()
        year_col = [c for c in df.columns if "year" in c.lower()][0]
        df = df.rename(columns={year_col: "Year"})
        col_map = {
            "Floods":    ["flood"],
            "Storms":    ["storm", "wind"],
            "Droughts":  ["drought"],
            "Wildfires": ["wildfire", "forest fire"],
            "Heatwaves": ["heat", "extreme temperature"],
        }
        result = pd.DataFrame()
        result["Year"] = df["Year"].astype(int)
        for out_col, keywords in col_map.items():
            matched = [c for c in df.columns if any(k in c.lower() for k in keywords)
                       and "death" not in c.lower() and "affected" not in c.lower()
                       and "damage" not in c.lower()]
            result[out_col] = df[matched[0]].fillna(0).astype(int) if matched else 0
        result = result[result["Year"] >= 1960].sort_values("Year").reset_index(drop=True)
        result["Total_Disasters"] = result[["Floods","Storms","Droughts","Wildfires","Heatwaves"]].sum(axis=1)
        result.to_csv("data/disasters.csv", index=False)
        print(f"   ✅ Saved disasters.csv — {len(result)} rows ({result['Year'].min()}–{result['Year'].max()})")
        return result
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        print("   ⚠️  Falling back to synthetic data...")
        return _synthetic_disasters()


# ══════════════════════════════════════════════════════
# 5. Regional Temperature (NASA GISTEMP Zonal)
#    Source: https://data.giss.nasa.gov/gistemp/
# ══════════════════════════════════════════════════════
def fetch_regional():
    print("🗺️  Fetching NASA GISTEMP zonal/regional data...")
    url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/ZonAnn.Ts+dSST.csv"
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), skiprows=1, na_values="***")
        df["Year"] = df["Year"].astype(int)
        zone_map = {
            "64N-90N": ("Arctic",             -12.0),
            "90S-64S": ("Antarctica",         -30.0),
            "24N-64N": ("North America/Europe", 10.0),
            "EQU-24N": ("Asia/North Africa",   24.0),
            "24S-EQU": ("Tropics",             26.0),
            "64S-24S": ("South America/Ocean", 12.0),
            "NHem":    ("North Hemisphere",    14.0),
            "SHem":    ("South Hemisphere",    13.0),
        }
        rows = []
        for zone_col, (region_name, baseline) in zone_map.items():
            if zone_col in df.columns:
                sub = df[["Year", zone_col]].dropna().copy()
                sub["Region"] = region_name
                sub["Avg_Temp_C"] = (sub[zone_col].astype(float) + baseline).round(2)
                rows.append(sub[["Year", "Region", "Avg_Temp_C"]])
        result = pd.concat(rows).sort_values(["Region","Year"]).reset_index(drop=True)
        result = result[result["Year"] >= 1950]
        result.to_csv("data/regional_temps.csv", index=False)
        print(f"   ✅ Saved regional_temps.csv — {len(result)} rows")
        return result
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        print("   ⚠️  Falling back to synthetic data...")
        return _synthetic_regional()


# ══════════════════════════════════════════════════════
# SYNTHETIC FALLBACKS (auto-used if any API call fails)
# ══════════════════════════════════════════════════════
def _synthetic_temperature():
    np.random.seed(42)
    years = np.arange(1880, 2024)
    trend = np.where(years < 1980, (years-1880)*0.003,
                     (years-1880)*0.003 + np.abs(years-1980)**1.6*0.0008)
    anomaly = trend + 0.1*np.sin(2*np.pi*years/3.7) + np.random.normal(0,0.08,len(years))
    df = pd.DataFrame({"Year": years, "Temp_Anomaly_C": anomaly.round(3),
                       "5yr_Smoothed": pd.Series(anomaly).rolling(5,center=True).mean().round(3)})
    df.to_csv("data/temperature.csv", index=False)
    return df

def _synthetic_co2():
    np.random.seed(42)
    years = np.arange(1958, 2024)
    growth = np.linspace(0.9, 2.8, len(years))
    co2 = 315 + np.cumsum(growth) + np.random.normal(0, 0.3, len(years))
    df = pd.DataFrame({"Year": years, "CO2_ppm": co2.round(2), "CO2_Annual_Increase": growth.round(2)})
    df.to_csv("data/co2.csv", index=False)
    return df

def _synthetic_sea_level():
    np.random.seed(42)
    years = np.arange(1880, 2024)
    rise = np.where(years < 1993, (years-1880)*1.4,
                    (years-1880)*1.4 + np.abs(years-1993)**1.8*0.12)
    noise = np.random.normal(0, 3, len(years))
    df = pd.DataFrame({"Year": years, "Sea_Level_mm": (rise+noise).round(1),
                       "Sea_Level_Smoothed": pd.Series(rise+noise).rolling(5,center=True).mean().round(1)})
    df.to_csv("data/sea_level.csv", index=False)
    return df

def _synthetic_disasters():
    np.random.seed(42)
    years = np.arange(1960, 2024)
    df = pd.DataFrame({
        "Year": years,
        "Floods":    (20 + (years-1960)*1.8 + np.random.poisson(5,len(years))).astype(int),
        "Storms":    (15 + (years-1960)*1.2 + np.random.poisson(4,len(years))).astype(int),
        "Droughts":  (5  + (years-1960)*0.8 + np.random.poisson(2,len(years))).astype(int),
        "Wildfires": (3  + (years-1960)*0.6 + np.random.poisson(2,len(years))).astype(int),
        "Heatwaves": (2  + (years-1960)*0.9 + np.random.poisson(1,len(years))).astype(int),
    })
    df["Total_Disasters"] = df[["Floods","Storms","Droughts","Wildfires","Heatwaves"]].sum(axis=1)
    df.to_csv("data/disasters.csv", index=False)
    return df

def _synthetic_regional():
    np.random.seed(42)
    regions = {"Arctic":(-15,0.08),"North America":(8,0.022),"Europe":(9,0.025),
               "Asia":(12,0.028),"Africa":(24,0.020),"South America":(20,0.018),
               "Australia/Oceania":(22,0.021),"Antarctica":(-30,0.045)}
    rows = []
    for region,(base,trend) in regions.items():
        for yr in range(1950,2024):
            rows.append({"Year":yr,"Region":region,
                         "Avg_Temp_C":round(base+trend*(yr-1950)+np.random.normal(0,0.4),2)})
    df = pd.DataFrame(rows)
    df.to_csv("data/regional_temps.csv", index=False)
    return df


# ══════════════════════════════════════════════════════
# RUN ALL
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 55)
    print("   CLIMATE CRISIS DASHBOARD — Data Pipeline")
    print("=" * 55 + "\n")

    fetch_temperature()
    fetch_co2()
    fetch_sea_level()
    fetch_disasters()
    fetch_regional()

    print("\n" + "=" * 55)
    print("   🎉 All datasets ready in data/ folder!")
    print("   👉 Next: python models/ml_predictions.py")
    print("   👉 Then: streamlit run app.py")
    print("=" * 55)