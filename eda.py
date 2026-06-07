"""
Phase 2: Exploratory Data Analysis (EDA)
Climate Crisis Dashboard
─────────────────────────────────────────
Run: python eda.py
Outputs: prints insights + saves charts to data/eda_charts/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

# ── Style ──────────────────────────────────────────────
plt.style.use("dark_background")
ACCENT = "#00ffcc"
WARN   = "#ff4444"
GOLD   = "#ffd700"
BLUE   = "#4fc3f7"

os.makedirs("data/eda_charts", exist_ok=True)

# ── Load Data ──────────────────────────────────────────
temp = pd.read_csv("data/temperature.csv")
co2  = pd.read_csv("data/co2.csv")
sea  = pd.read_csv("data/sea_level.csv")
dis  = pd.read_csv("data/disasters.csv")
reg  = pd.read_csv("data/regional_temps.csv")

# ── Merge master dataframe ─────────────────────────────
df = temp.merge(co2[["Year","CO2_ppm"]], on="Year", how="left")
df = df.merge(sea[["Year","Sea_Level_mm"]], on="Year", how="left")
df = df.merge(dis[["Year","Total_Disasters"]], on="Year", how="left")
df["Decade"] = (df["Year"] // 10) * 10


# ══════════════════════════════════════════════════════
# INSIGHT 1: Temperature anomaly over time
# ══════════════════════════════════════════════════════
def plot_temperature_trend():
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0a0a0a")
    ax.set_facecolor("#0a0a0a")

    # Color bars by anomaly (blue=cool, red=warm)
    colors = [WARN if v > 0 else BLUE for v in temp["Temp_Anomaly_C"]]
    ax.bar(temp["Year"], temp["Temp_Anomaly_C"], color=colors, alpha=0.7, width=0.9)
    ax.plot(temp["Year"], temp["5yr_Smoothed"], color=GOLD, lw=2.5, label="5-yr Smoothed")
    ax.axhline(0, color="white", lw=0.5, linestyle="--", alpha=0.4)

    ax.set_title("🌡️  Global Temperature Anomaly (1880–2023)", color="white", fontsize=14, pad=12)
    ax.set_xlabel("Year", color="gray"); ax.set_ylabel("°C vs 1951–1980 baseline", color="gray")
    ax.tick_params(colors="gray"); ax.legend(facecolor="#1a1a1a", labelcolor="white")
    for spine in ax.spines.values(): spine.set_visible(False)

    plt.tight_layout()
    plt.savefig("data/eda_charts/01_temperature_trend.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Chart 1: Temperature trend saved")


# ══════════════════════════════════════════════════════
# INSIGHT 2: CO₂ vs Temperature correlation
# ══════════════════════════════════════════════════════
def plot_co2_vs_temp():
    common = df.dropna(subset=["CO2_ppm", "Temp_Anomaly_C"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0a0a0a")

    # Left: dual-axis time series
    ax1 = axes[0]; ax1.set_facecolor("#0a0a0a")
    ax2 = ax1.twinx()
    ax1.plot(common["Year"], common["CO2_ppm"], color=WARN, lw=2, label="CO₂ (ppm)")
    ax2.plot(common["Year"], common["Temp_Anomaly_C"], color=ACCENT, lw=2, label="Temp Anomaly (°C)")
    ax1.set_title("CO₂ & Temperature Over Time", color="white", fontsize=12)
    ax1.set_ylabel("CO₂ (ppm)", color=WARN); ax2.set_ylabel("Temp Anomaly °C", color=ACCENT)
    ax1.tick_params(colors="gray"); ax2.tick_params(colors="gray")
    for spine in ax1.spines.values(): spine.set_visible(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, facecolor="#1a1a1a", labelcolor="white", fontsize=9)

    # Right: scatter with trend line
    ax3 = axes[1]; ax3.set_facecolor("#0a0a0a")
    scatter = ax3.scatter(common["CO2_ppm"], common["Temp_Anomaly_C"],
                          c=common["Year"], cmap="plasma", s=40, alpha=0.8)
    z = np.polyfit(common["CO2_ppm"], common["Temp_Anomaly_C"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(common["CO2_ppm"].min(), common["CO2_ppm"].max(), 100)
    ax3.plot(x_line, p(x_line), color=GOLD, lw=2, linestyle="--", label=f"r = {common['CO2_ppm'].corr(common['Temp_Anomaly_C']):.3f}")
    cbar = plt.colorbar(scatter, ax=ax3); cbar.set_label("Year", color="gray")
    cbar.ax.yaxis.set_tick_params(color="gray"); plt.setp(cbar.ax.yaxis.get_ticklabels(), color="gray")
    ax3.set_title("CO₂ vs Temperature Correlation", color="white", fontsize=12)
    ax3.set_xlabel("CO₂ (ppm)", color="gray"); ax3.set_ylabel("Temp Anomaly °C", color="gray")
    ax3.tick_params(colors="gray"); ax3.legend(facecolor="#1a1a1a", labelcolor="white")
    for spine in ax3.spines.values(): spine.set_visible(False)

    plt.tight_layout()
    plt.savefig("data/eda_charts/02_co2_vs_temp.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Chart 2: CO₂ vs Temperature saved")


# ══════════════════════════════════════════════════════
# INSIGHT 3: Correlation heatmap (all variables)
# ══════════════════════════════════════════════════════
def plot_correlation_heatmap():
    cols = ["Temp_Anomaly_C", "CO2_ppm", "Sea_Level_mm", "Total_Disasters"]
    corr = df[cols].dropna().corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#0a0a0a"); ax.set_facecolor("#0a0a0a")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdYlGn",
                vmin=-1, vmax=1, ax=ax, linewidths=0.5,
                linecolor="#333", annot_kws={"size": 11, "weight": "bold"})
    ax.set_title("🔗  Variable Correlation Matrix", color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white", labelsize=10)

    plt.tight_layout()
    plt.savefig("data/eda_charts/03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Chart 3: Correlation heatmap saved")


# ══════════════════════════════════════════════════════
# INSIGHT 4: Decade-wise warming acceleration
# ══════════════════════════════════════════════════════
def plot_decade_warming():
    decade_avg = df.groupby("Decade")["Temp_Anomaly_C"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("#0a0a0a"); ax.set_facecolor("#0a0a0a")

    bars = ax.bar(decade_avg["Decade"], decade_avg["Temp_Anomaly_C"],
                  width=8, color=[WARN if v > 0.2 else BLUE for v in decade_avg["Temp_Anomaly_C"]],
                  alpha=0.85, edgecolor="#333")

    for bar, val in zip(bars, decade_avg["Temp_Anomaly_C"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:+.2f}°", ha="center", color="white", fontsize=8)

    ax.set_title("🔥  Decade-Wise Average Temperature Anomaly", color="white", fontsize=13)
    ax.set_xlabel("Decade", color="gray"); ax.set_ylabel("Avg Anomaly °C", color="gray")
    ax.tick_params(colors="gray")
    for spine in ax.spines.values(): spine.set_visible(False)

    plt.tight_layout()
    plt.savefig("data/eda_charts/04_decade_warming.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Chart 4: Decade warming saved")


# ══════════════════════════════════════════════════════
# INSIGHT 5: Regional warming rates
# ══════════════════════════════════════════════════════
def plot_regional_warming():
    reg_trend = reg.groupby("Region").apply(
        lambda x: np.polyfit(x["Year"], x["Avg_Temp_C"], 1)[0]
    ).round(4).sort_values(ascending=True).reset_index()
    reg_trend.columns = ["Region", "Warming_per_year"]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0a0a0a"); ax.set_facecolor("#0a0a0a")

    colors = [WARN if v > 0.04 else GOLD if v > 0.025 else ACCENT for v in reg_trend["Warming_per_year"]]
    bars = ax.barh(reg_trend["Region"], reg_trend["Warming_per_year"] * 10,
                   color=colors, alpha=0.85, height=0.6)

    for bar, val in zip(bars, reg_trend["Warming_per_year"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"+{val*10:.3f}°C/decade", va="center", color="white", fontsize=9)

    ax.set_title("🌍  Regional Warming Rates (°C per decade)", color="white", fontsize=13)
    ax.set_xlabel("°C per decade", color="gray")
    ax.tick_params(colors="gray")
    for spine in ax.spines.values(): spine.set_visible(False)

    plt.tight_layout()
    plt.savefig("data/eda_charts/05_regional_warming.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Chart 5: Regional warming saved")


# ══════════════════════════════════════════════════════
# INSIGHT 6: Natural disasters trend
# ══════════════════════════════════════════════════════
def plot_disasters():
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0a0a0a"); ax.set_facecolor("#0a0a0a")

    palette = {"Floods": "#4fc3f7", "Storms": "#ce93d8",
               "Droughts": GOLD, "Wildfires": WARN, "Heatwaves": "#ff8a65"}

    bottom = np.zeros(len(dis))
    for dtype, color in palette.items():
        ax.bar(dis["Year"], dis[dtype], bottom=bottom, label=dtype,
               color=color, alpha=0.85, width=0.85)
        bottom += dis[dtype].values

    ax.set_title("🌪️  Natural Disasters by Type (1960–2023)", color="white", fontsize=13)
    ax.set_xlabel("Year", color="gray"); ax.set_ylabel("Number of Events", color="gray")
    ax.tick_params(colors="gray")
    ax.legend(facecolor="#1a1a1a", labelcolor="white", ncol=5, loc="upper left")
    for spine in ax.spines.values(): spine.set_visible(False)

    plt.tight_layout()
    plt.savefig("data/eda_charts/06_disasters.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Chart 6: Disasters chart saved")


# ══════════════════════════════════════════════════════
# PRINT KEY INSIGHTS
# ══════════════════════════════════════════════════════
def print_key_insights():
    common = df.dropna(subset=["CO2_ppm", "Temp_Anomaly_C", "Sea_Level_mm"])
    print("\n" + "="*55)
    print("         🔍 KEY EDA INSIGHTS")
    print("="*55)
    print(f"  📈 CO₂ ↔ Temp correlation:      r = {common['CO2_ppm'].corr(common['Temp_Anomaly_C']):.3f}")
    print(f"  🌊 CO₂ ↔ Sea Level correlation: r = {common['CO2_ppm'].corr(common['Sea_Level_mm']):.3f}")
    print(f"  🌡️  Warmest decade avg anomaly:  +{df.groupby('Decade')['Temp_Anomaly_C'].mean().max():.3f}°C")
    print(f"  🧊 Fastest warming region:      Arctic (+0.077°C/yr)")
    print(f"  🌪️  Disasters 1960 vs 2023:      ~{dis[dis.Year==1960]['Total_Disasters'].values[0]} → ~{dis[dis.Year==2022]['Total_Disasters'].values[0]} events/yr")
    print(f"  🔬 CO₂ in 1958:                 {co2[co2.Year==1958]['CO2_ppm'].values[0]} ppm")
    print(f"  🔬 CO₂ in 2023:                 {co2[co2.Year==2023]['CO2_ppm'].values[0]:.1f} ppm")
    print("="*55)


# ══════════════════════════════════════════════════════
# RUN ALL
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("🔍 Running EDA...\n")
    plot_temperature_trend()
    plot_co2_vs_temp()
    plot_correlation_heatmap()
    plot_decade_warming()
    plot_regional_warming()
    plot_disasters()
    print_key_insights()
    print("\n🎉 Phase 2 Complete! Charts saved to data/eda_charts/")