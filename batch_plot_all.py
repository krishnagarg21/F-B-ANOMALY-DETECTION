import os
import pandas as pd
import matplotlib.pyplot as plt

# Load data
batch_df = pd.read_csv("data/fnb_batches.csv")
timeseries_df = pd.read_csv("data/fnb_timeseries_anomaly_detected.csv")

# Create plots directory if not exists
os.makedirs("plots", exist_ok=True)

# Loop through all batches
for batch_id in batch_df["batch_id"]:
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
    plt.title(f"Oven Zone Temperatures - Batch {batch_id} | Quality: {batch_df.loc[batch_df['batch_id']==batch_id, 'final_quality'].values[0]}")
    plt.legend()
    plt.xticks(rotation=45)
    
    # Save the plot
    plt.tight_layout()
    plt.savefig(f"plots/oven_temp_batch_{batch_id}.png", dpi=300)
    plt.close()

print(f"✅ All batch plots saved in 'plots/' folder")

