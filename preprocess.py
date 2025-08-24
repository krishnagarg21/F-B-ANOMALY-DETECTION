# preprocess.py
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess():
    # Load datasets
    df = pd.read_csv("data/fnb_timeseries.csv")
    
    # Convert categorical columns to numeric
    df = pd.get_dummies(df, columns=["recipe_type", "shift", "phase"])

    # Scale numeric features
    scaler = StandardScaler()
    num_features = ["mixer_speed_rpm", "oven_z1_c", "oven_z2_c", "oven_z3_c",
                    "proof_temp_c", "belt_speed_mpm", "line_pressure_bar", "line_pH",
                    "viscosity_cp", "core_temp_c", "product_moisture"]

    df[num_features] = scaler.fit_transform(df[num_features])

    return df
