import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/f1_cleaned.csv")

plt.figure(figsize=(8,5))
sns.histplot(df["LapTime"], bins=50)
plt.title("Distribution of Lap Times")
plt.savefig("lap_time_distribution.png")
plt.show()

numeric = df.select_dtypes(include="number")

plt.figure(figsize=(10,8))
sns.heatmap(numeric.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x="Compound", y="LapTime", data=df)
plt.xticks(rotation=45)
plt.savefig("compound_boxplot.png")
plt.show()