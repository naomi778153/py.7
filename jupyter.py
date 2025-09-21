# =======================================
# Assignment: Analyzing Data with Pandas and Visualizing Results with Matplotlib
# =======================================

# Task 1: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt

# Optional: for nicer visuals
import seaborn as sns
sns.set(style="whitegrid")

# --- Load dataset ---
try:
    # Example: Using Iris dataset from seaborn
    df = sns.load_dataset("iris")   # replace with pd.read_csv("your_dataset.csv")
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: Dataset file not found. Please check the path.")
except Exception as e:
    print("An error occurred while loading the dataset:", e)

# Display first few rows
print("\n--- First 5 rows of dataset ---")
print(df.head())

# Dataset structure
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# Clean missing values (if any)
df = df.dropna()   # alternatively: df.fillna(df.mean(), inplace=True)

# =======================================
# Task 2: Basic Data Analysis
# =======================================

# Descriptive statistics
print("\n--- Basic Statistics ---")
print(df.describe())

# Grouping example: average petal_length per species
grouped = df.groupby("species")["petal_length"].mean()
print("\n--- Average Petal Length per Species ---")
print(grouped)

# Interesting patterns
# Example: correlation matrix
print("\n--- Correlation Matrix ---")
print(df.corr(numeric_only=True))

# =======================================
# Task 3: Data Visualization
# =======================================

# 1. Line Chart (trend example – here we simulate with index)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="blue")
plt.title("Sepal Length Trend Over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(8,5))
grouped.plot(kind="bar", color=["skyblue", "salmon", "limegreen"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.show()

# 3. Histogram (distribution of sepal_width)
plt.figure(figsize=(8,5))
plt.hist(df["sepal_width"], bins=20, color="purple", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal_length vs petal_length)
plt.figure(figsize=(8,5))
plt.scatter(df["sepal_length"], df["petal_length"], c="green", alpha=0.7)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.show()

# =======================================
# Findings & Observations
# =======================================

"""
Observations:
1. The dataset contains 3 species of iris flowers.
2. Petal length varies significantly by species – setosa has much smaller petals compared to versicolor and virginica.
3. Sepal width is normally distributed around 3.0.
4. There is a positive correlation between sepal length and petal length, indicating that larger flowers generally have longer petals.
"""
