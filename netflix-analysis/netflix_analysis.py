"""Netflix Data Analysis — Python Project by Saloni Modi
Pandas + Matplotlib charts. Dataset: realistic sample data (4,200 titles).
Run: python netflix_analysis.py
"""
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("netflix_titles_sample.csv")
print("Total titles:", len(df))
print(df["Type"].value_counts())

plt.style.use("dark_background")

# 1. Movies vs TV Shows
fig, ax = plt.subplots(figsize=(7, 5))
df["Type"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax,
                              colors=["#e50914", "#f5c518"])
ax.set_ylabel(""); ax.set_title("Movies vs TV Shows")
plt.tight_layout(); plt.savefig("chart_movies_vs_tv.png", dpi=150); plt.close()

# 2. Top 10 Genres
fig, ax = plt.subplots(figsize=(10, 6))
df["Genre"].value_counts().head(10).plot(kind="bar", ax=ax, color="#e50914")
ax.set_title("Top Genres"); ax.set_xlabel("Genre"); ax.set_ylabel("Titles")
plt.xticks(rotation=30); plt.tight_layout(); plt.savefig("chart_top_genres.png", dpi=150); plt.close()

# 3. Top Countries
fig, ax = plt.subplots(figsize=(10, 6))
df["Country"].value_counts().head(8).plot(kind="barh", ax=ax, color="#2563eb")
ax.set_title("Titles by Country"); ax.set_xlabel("Titles")
plt.tight_layout(); plt.savefig("chart_countries.png", dpi=150); plt.close()

# 4. Release Year Trend
fig, ax = plt.subplots(figsize=(10, 6))
df["ReleaseYear"].value_counts().sort_index().plot(kind="line", marker="o", ax=ax, color="#16a34a")
ax.set_title("Titles by Release Year"); ax.set_xlabel("Year"); ax.set_ylabel("Titles")
plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig("chart_year_trend.png", dpi=150); plt.close()

# 5. Average Rating by Genre
fig, ax = plt.subplots(figsize=(10, 6))
df.groupby("Genre")["Rating"].mean().sort_values().plot(kind="barh", ax=ax, color="#f59e0b")
ax.set_title("Average Rating by Genre"); ax.set_xlabel("Rating")
plt.tight_layout(); plt.savefig("chart_rating_by_genre.png", dpi=150); plt.close()

print("5 charts ban gaye: chart_movies_vs_tv.png, chart_top_genres.png,")
print("chart_countries.png, chart_year_trend.png, chart_rating_by_genre.png")
