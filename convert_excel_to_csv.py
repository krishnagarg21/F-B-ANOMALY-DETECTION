import pandas as pd

# Load the Excel file
excel_file = "Fnb_Process_Data_Batch_Wise.xlsx"  # Path to your Excel file
df = pd.read_excel(excel_file)

# Save as CSV
csv_file = "Fnb_Process_Data_Batch_Wise.csv"  # Desired CSV file name
df.to_csv(csv_file, index=False)

print(f"Excel file converted to CSV successfully: {csv_file}")
