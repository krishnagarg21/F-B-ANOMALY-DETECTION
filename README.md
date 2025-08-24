# F\&B-Anomaly-Detection

**F\&B-Anomaly-Detection** is a comprehensive solution for detecting and analyzing anomalies in industrial Food & Beverage (F\&B) processes. It allows interactive data upload, preprocessing, visualization, statistical and ML-based anomaly detection, and provides actionable insights—all via a user-friendly dashboard.

---

## 🔹 Features

* **Upload Data:** Supports CSV and Excel batch/process data.
* **Data Preprocessing:** Handles missing values, outliers, and performs feature engineering.
* **Anomaly Detection:** Detect anomalies using:

  * Statistical Z-score method
  * Machine Learning (Isolation Forest)
* **Interactive Visualization:** Trend plots, anomaly highlighting, and filtering by variables.
* **Batch Analysis:** Explore anomalies batch-wise.
* **Recommendations:** Provides actionable suggestions for detected anomalies.
* **Download Results:** Export processed datasets and anomaly reports (CSV/Excel).
* **Streamlit Dashboard:** User-friendly interface for real-time analysis.
* **Modular Codebase:** Clean separation for analysis, plotting, and model logic.

---

## 🔹 Project Structure

```
F&B-ANOMALY-DETECTION/
│
├── __pycache__/                    # Python cache files
├── data/                           # Input datasets
│   ├── fnb_batches.csv
│   ├── Fnb_Process_Data_Batch_Wise.csv
│   ├── fnb_timeseries_anomaly_detected.csv
│   ├── fnb_timeseries.csv
│   └── sample.csv
│
├── plots/                          # Generated figures/screenshots
├── venv/                           # Python virtual environment
│
├── anomalies_detected.csv           # Output: anomaly summary
├── anomaly_model.py                # ML anomaly detection logic
├── batch_analysis.py               # Batch-level analysis utilities
├── batch_plot_all.py               # Batch-wise plotting scripts
├── cleaned_data.csv                # Output: cleaned dataset
├── convert_excel_to_csv.py         # Excel-to-CSV conversion utility
├── fnb_process_analysis.py         # Streamlit dashboard
├── Fnb_Process_Data_Batch_Wise.xlsx # Sample dataset
├── generate_dataset.py             # Synthetic/test data generator
├── main.py                         # Optional entry point
├── preprocess.py                   # Data cleaning & preprocessing
├── README.md                       # Project documentation
└── requirements.txt                # Python dependencies
```

---

## 🔹 Getting Started

### 1. Fork and Clone the Repository

**Step 1: Fork the repository**

* Go to the repository on GitHub and click **Fork** (top-right corner) to create your own copy.

**Step 2: Clone the repository locally**

```bash
git clone https://github.com/krishnagarg21/F&B-Anomaly-Detection.git
cd F&B-Anomaly-Detection
```

---

### 2. Setup Python Environment

```bash
python -m venv venv
# Activate environment
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate
pip install -r requirements.txt
```

---

### 3. Prepare Data

* Place your input CSV/Excel datasets inside the `data/` folder.
* Example: `Fnb_Process_Data_Batch_Wise.xlsx`

---

### 4. Run Streamlit Dashboard

```bash
streamlit run fnb_process_analysis.py
```

* Open the provided URL in your browser.
* Upload, visualize, analyze, and download results from the interactive dashboard.

---

## 🔹 Key Scripts/Modules

| Script                                       | Purpose                                                                                   |
| -------------------------------------------- | ----------------------------------------------------------------------------------------- |
| **fnb\_process\_analysis.py**                | Main Streamlit dashboard for data upload, visualization, anomaly detection, and downloads |
| **anomaly\_model.py**                        | Implements statistical and ML anomaly detection algorithms                                |
| **batch\_analysis.py / batch\_plot\_all.py** | Utilities for batch-level analytics and plotting                                          |
| **preprocess.py**                            | Handles data cleaning, missing values, and feature engineering                            |
| **generate\_dataset.py**                     | Generates synthetic/test datasets                                                         |
| **convert\_excel\_to\_csv.py**               | Converts Excel files to CSV format                                                        |
| **main.py**                                  | Optional project entry point                                                              |

---

## 🔹 Input Data Format

Datasets should contain batch/process records with columns like:

\| Batch\_ID | Date | Ingredient\_Wt | Mixer\_Speed | Oven\_Temp | Bake\_Time | Final\_Weight | QC\_Score | ... |

---

## 🔹 Outputs

* **Anomaly Summary:** `anomalies_detected.csv`
* **Cleaned Data:** `cleaned_data.csv`
* **Processed Results:** Downloadable via dashboard (CSV/Excel)

---

## 🔹 Dependencies

See `requirements.txt`:

* pandas
* scikit-learn
* streamlit
* plotly
* matplotlib
* openpyxl

---

## 🔹 Contributing

* Fork the repository
* Create a new branch for your feature/fix
* Submit a pull request for review

---

## 🔹 Contact

**Krishna Garg**
Email: [krishnagarga21@gmail.com](mailto:krishnagarga21@gmail.com)
Phone: +91 9518820758

---