import pandas as pd
import matplotlib.pyplot as plt
import pycountry

df = pd.read_csv(
    "API_SP.POP.TOTL_DS2_en_csv_v2_38144.csv",
    skiprows=4
)

country_codes = {
    country.alpha_3 for country in pycountry.countries
}


data = df[df['Country Code'].isin(country_codes)]

data = data[['Country Name', '2024']].dropna()

top10 = data.sort_values(
    by='2024', ascending=False
).head(10)

plt.figure(figsize=(12, 6))

plt.bar(top10['Country Name'], top10['2024'] / 1_000_000_000)

plt.xlabel("Countries")
plt.ylabel("Population (Billions)")
plt.title("Top 10 Most Populated Countries in 2024")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("population_chart.png", dpi=300)

plt.show()

