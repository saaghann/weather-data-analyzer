import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible synthetic weather dataset: 500 days × 5 Indian cities = 2,500 records.
rng = np.random.default_rng(42)
dates = pd.date_range("2025-01-01", periods=500, freq="D")
cities = ["Kolkata", "Delhi", "Mumbai", "Bengaluru", "Chennai"]

city_params = {
    "Kolkata":   {"base": 27, "amp": 6.5, "humid": 72, "rain": 4.8, "wind": 11},
    "Delhi":     {"base": 25, "amp": 12.0, "humid": 48, "rain": 2.2, "wind": 9},
    "Mumbai":    {"base": 28, "amp": 3.5, "humid": 76, "rain": 6.5, "wind": 14},
    "Bengaluru": {"base": 24, "amp": 4.0, "humid": 64, "rain": 3.4, "wind": 12},
    "Chennai":   {"base": 29, "amp": 4.0, "humid": 70, "rain": 5.2, "wind": 13},
}

rows = []
for city in cities:
    p = city_params[city]
    for date in dates:
        day_of_year = date.dayofyear
        # Broad seasonal cycle, with city-specific noise.
        seasonal_temp = p["base"] + p["amp"] * np.sin(2 * np.pi * (day_of_year - 105) / 365)
        temperature = seasonal_temp + rng.normal(0, 2.2)
        humidity = np.clip(p["humid"] + 12 * np.sin(2 * np.pi * (day_of_year - 175) / 365) + rng.normal(0, 8), 20, 100)
        
        # Monsoon-weighted rainfall probability and amount, with regional variation.
        monsoon = 1 if date.month in [6, 7, 8, 9] else 0
        rain_probability = min(0.88, (0.12 + 0.42 * monsoon) * (1.0 if city != "Delhi" else 0.8))
        if rng.random() < rain_probability:
            rainfall = max(0, rng.gamma(shape=1.5, scale=p["rain"] * (1.8 if monsoon else 0.55)))
        else:
            rainfall = 0.0
        
        wind_speed = max(0.5, rng.normal(p["wind"] + (3 if monsoon else 0), 3.0))
        rows.append({
            "Date": date.strftime("%Y-%m-%d"),
            "City": city,
            "Temperature": round(float(temperature), 1),
            "Humidity": round(float(humidity), 1),
            "Rainfall": round(float(rainfall), 1),
            "Wind Speed": round(float(wind_speed), 1),
        })

df = pd.DataFrame(rows)
out_dir = Path("/mnt/data/weather-data-analyzer")
out_dir.mkdir(parents=True, exist_ok=True)
csv_path = out_dir / "weather.csv"
df.to_csv(csv_path, index=False)

print(f"Created: {csv_path}")
print(f"Records: {len(df):,}")
print(f"Cities: {', '.join(cities)}")
print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
print("\nPreview:")
print(df.head(10).to_string(index=False))



# ==============================================
# WEATHER STATISTICS
# ==============================================

print("\n========== WEATHER STATISTICS ==========")

# Average temperature
average_temp = df["Temperature"].mean()

# Maximum temperature
maximum_temp = df["Temperature"].max()

# Minimum temperature
minimum_temp = df["Temperature"].min()

# Average humidity
average_humidity = df["Humidity"].mean()

# Total rainfall
total_rainfall = df["Rainfall"].sum()

# Average wind speed
average_wind = df["Wind Speed"].mean()


print("Average Temperature:", round(average_temp, 2), "°C")
print("Maximum Temperature:", maximum_temp, "°C")
print("Minimum Temperature:", minimum_temp, "°C")
print("Average Humidity:", round(average_humidity, 2), "%")
print("Total Rainfall:", round(total_rainfall, 2), "mm")
print("Average Wind Speed:", round(average_wind, 2), "km/h")


# ==============================================
# CITY-WISE WEATHER ANALYSIS
# ==============================================

print("\n========== CITY-WISE WEATHER ANALYSIS ==========")

city_analysis = df.groupby("City").agg({

    "Temperature": ["mean", "max", "min"],
    "Humidity": "mean",
    "Rainfall": "sum",
    "Wind Speed": "mean"

})

print(city_analysis.round(2))


# ==============================================
# TEMPERATURE EXTREME ANALYSIS
# ==============================================

print("\n========== TEMPERATURE EXTREME ANALYSIS ==========")

# Hottest recorded temperature
hottest_record = df.loc[df["Temperature"].idxmax()]

# Coldest recorded temperature
coldest_record = df.loc[df["Temperature"].idxmin()]

print("\nHottest Weather Record:")
print("City:", hottest_record["City"])
print("Date:", hottest_record["Date"])
print("Temperature:", hottest_record["Temperature"], "°C")

print("\nColdest Weather Record:")
print("City:", coldest_record["City"])
print("Date:", coldest_record["Date"])
print("Temperature:", coldest_record["Temperature"], "°C")


# Average temperature by city
city_temperature = df.groupby("City")["Temperature"].mean()

hottest_city = city_temperature.idxmax()
coldest_city = city_temperature.idxmin()

print("\nHottest City (Average Temperature):", hottest_city)
print("Coldest City (Average Temperature):", coldest_city)


# ==============================================
# MONTHLY WEATHER TREND ANALYSIS
# ==============================================

print("\n========== MONTHLY WEATHER TRENDS ==========")

# Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"])

# Extract month and year
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year

# Group data by year and month
monthly_analysis = df.groupby(["Year", "Month"]).agg({

    "Temperature": "mean",
    "Rainfall": "sum",
    "Humidity": "mean"

})

print("\nMonthly Weather Analysis:")
print(monthly_analysis.round(2))


# ==============================================
# WEATHER DATA VISUALIZATION
# ==============================================

import matplotlib.pyplot as plt


# CHART 1: Average Temperature by City

city_temperature = df.groupby("City")["Temperature"].mean()

plt.figure(figsize=(9, 5))

plt.bar(city_temperature.index, city_temperature.values)

plt.title("Average Temperature by City")
plt.xlabel("City")
plt.ylabel("Temperature (°C)")

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# CHART 2: Total Rainfall by City

city_rainfall = df.groupby("City")["Rainfall"].sum()

plt.figure(figsize=(9, 5))

plt.bar(city_rainfall.index, city_rainfall.values)

plt.title("Total Rainfall by City")
plt.xlabel("City")
plt.ylabel("Rainfall (mm)")

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# CHART 3: Monthly Temperature Trends

monthly_temperature = df.groupby(
    ["Year", "Month"]
)["Temperature"].mean()

plt.figure(figsize=(12, 5))

plt.plot(
    range(len(monthly_temperature)),
    monthly_temperature.values,
    marker="o"
)

plt.title("Monthly Average Temperature Trends")
plt.xlabel("Month Index")
plt.ylabel("Temperature (°C)")

plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ==============================================
# WEATHER INSIGHTS AND FINDINGS
# ==============================================

print("\n========== WEATHER INSIGHTS ==========")

# 1. City with highest average temperature
city_avg_temp = df.groupby("City")["Temperature"].mean()

hottest_city = city_avg_temp.idxmax()
hottest_avg = city_avg_temp.max()

print(
    f"\n1. {hottest_city} has the highest average temperature "
    f"of {hottest_avg:.2f} °C."
)


# 2. City with lowest average temperature
coldest_city = city_avg_temp.idxmin()
coldest_avg = city_avg_temp.min()

print(
    f"2. {coldest_city} has the lowest average temperature "
    f"of {coldest_avg:.2f} °C."
)


# 3. City with highest rainfall
city_total_rainfall = df.groupby("City")["Rainfall"].sum()

rainiest_city = city_total_rainfall.idxmax()
rainiest_amount = city_total_rainfall.max()

print(
    f"3. {rainiest_city} recorded the highest total rainfall "
    f"of {rainiest_amount:.2f} mm."
)


# 4. City with highest average humidity
city_avg_humidity = df.groupby("City")["Humidity"].mean()

most_humid_city = city_avg_humidity.idxmax()

print(
    f"4. {most_humid_city} has the highest average humidity "
    f"of {city_avg_humidity.max():.2f}%."
)


# 5. Overall weather summary
print("\n========== OVERALL SUMMARY ==========")

print("Total Weather Records:", len(df))
print("Number of Cities:", df["City"].nunique())

print(
    "Overall Average Temperature:",
    round(df["Temperature"].mean(), 2), "°C"
)

print(
    "Overall Average Humidity:",
    round(df["Humidity"].mean(), 2), "%"
)

print(
    "Overall Total Rainfall:",
    round(df["Rainfall"].sum(), 2), "mm"
)

print("\nWeather analysis completed successfully!")
