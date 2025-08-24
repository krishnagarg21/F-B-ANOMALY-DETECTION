import streamlit as st
import pandas as pd
import io

# --------------------------
# Function: Convert DF to Excel
# --------------------------
def to_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Sheet1")
    return output.getvalue()

# --------------------------
# Function: Recommendation System
# --------------------------
def generate_recommendation(row):
    """
    Example logic for recommendations.
    Modify this function based on your domain rules.
    """
    if row["Severity"] == "High":
        return "⚠️ Immediate Action Required"
    elif row["Severity"] == "Medium":
        return "⚠️ Review Process & Take Preventive Action"
    else:
        return "✅ Monitor – No Critical Action"

# --------------------------
# Streamlit App
# --------------------------
st.title("📊 F&B Process Analysis Dashboard")

# File Upload
uploaded_file = st.file_uploader("Upload your Excel/CSV file", type=["xlsx", "csv"])

if uploaded_file:
    # Load Data
    if uploaded_file.name.endswith("csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📑 Preview of Data")
    st.dataframe(df.head())

    # Add Recommendation Column
    if "Severity" in df.columns:
        df["Recommendation"] = df.apply(generate_recommendation, axis=1)
        st.success("✅ Recommendations generated based on Severity.")

    # --------------------------
    # Excel Download Button
    # --------------------------
    excel_data = to_excel(df)
    st.download_button(
        label="📥 Download Processed Data (Excel)",
        data=excel_data,
        file_name="processed_data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    # --------------------------
    # Graph Section
    # --------------------------
    st.subheader("📈 Graphical Analysis")

    numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if len(numeric_columns) >= 2:
        x_axis = st.selectbox("Select X-axis:", numeric_columns, key="x_axis")
        y_axis = st.selectbox("Select Y-axis:", numeric_columns, key="y_axis")

        if st.button("Generate Graph"):
            st.line_chart(df.set_index(x_axis)[y_axis])

    # --------------------------
    # Show Final Data with Recommendations
    # --------------------------
    st.subheader("✅ Final Data with Recommendations")
    st.dataframe(df)
else:
    st.info("👆 Please upload a CSV or Excel file to begin.")
