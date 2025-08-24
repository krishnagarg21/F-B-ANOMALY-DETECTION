import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. Load Data
# -----------------------------
batch_df = pd.read_csv("data/fnb_batches.csv")
timeseries_df = pd.read_csv("data/fnb_timeseries_anomaly_detected.csv")

print("Batch Summary (first 5 rows):")
print(batch_df.head())
print("\nTimeseries Data (first 5 rows):")
print(timeseries_df.head())

# -----------------------------
# 2. Count anomalies per batch
# -----------------------------
anomaly_count = timeseries_df.groupby("batch_id")["predicted_anomaly"].apply(lambda x: (x==-1).sum())
batch_df["num_anomalies"] = batch_df["batch_id"].map(anomaly_count)

print("\nBatch Summary with Anomaly Count:")
print(batch_df[["batch_id", "final_quality", "num_anomalies", "defect_type"]].head(10))

# -----------------------------
# 3. Plot: Number of anomalies per batch
# -----------------------------
plt.figure(figsize=(12,6))
plt.bar(batch_df["batch_id"], batch_df["num_anomalies"], color='skyblue')
plt.xlabel("Batch ID")
plt.ylabel("Number of Anomalies")
plt.title("Anomalies Detected Per Batch")
plt.show()

# -----------------------------
# 4. Plot: Oven temperatures for a specific batch
# -----------------------------
batch_id = 1  # change batch ID to visualize different batches
batch_data = timeseries_df[timeseries_df["batch_id"] == batch_id]

plt.figure(figsize=(14,6))
plt.plot(batch_data["timestamp"], batch_data["oven_z1_c"], label="Oven Z1")
plt.plot(batch_data["timestamp"], batch_data["oven_z2_c"], label="Oven Z2")
plt.plot(batch_data["timestamp"], batch_data["oven_z3_c"], label="Oven Z3")

# Highlight anomalies
anomaly_times = batch_data[batch_data["predicted_anomaly"]==-1]["timestamp"]
plt.scatter(anomaly_times, batch_data.loc[batch_data["predicted_anomaly"]==-1, "oven_z1_c"],
            color='red', label="Anomaly")

plt.xlabel("Time")
plt.ylabel("Temperature (°C)")
plt.title(f"Oven Zone Temperatures - Batch {batch_id}")
plt.legend()
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# 5. Plot: Boxplot for Pass vs Fail batches
# -----------------------------
plt.figure(figsize=(10,5))
sns.boxplot(x="final_quality", y="num_anomalies", data=batch_df)
plt.title("Number of Anomalies in Pass vs Fail Batches")
plt.show()

# -----------------------------
# 6. Merge raw material info from timeseries
# -----------------------------
raw_materials = timeseries_df.groupby("batch_id").first()[["flour_kg", "water_kg", "sugar_kg", "yeast_kg", "salt_kg", "oil_kg"]]
batch_df = batch_df.merge(raw_materials, on="batch_id")

# -----------------------------
# 7. Correlation heatmap
# -----------------------------
numeric_cols = ["ambient_temp_c", "time_since_maint_hr", "flour_kg", "water_kg",
                "sugar_kg", "yeast_kg", "salt_kg", "oil_kg", "num_anomalies", "quality_score"]

corr_matrix = batch_df[numeric_cols].corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Between Process Variables and Quality Score")
plt.show()

print("\n✅ Batch analysis complete!")
