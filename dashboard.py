import os
import streamlit as st
import requests
import pandas as pd

API_URL = "https://fde-grid-api.onrender.com"

st.set_page_config(page_title="400kV Grid Fault AI", layout="wide")
st.title("⚡ 400kV Substation Fault & AI Shift Handover Dashboard")

# --- SIDEBAR: CSV UPLOAD ---
st.sidebar.header("📂 Bulk Fault Ingestion")
uploaded_file = st.sidebar.file_uploader("Upload Tripping Log (.csv)", type=["csv"])
if uploaded_file is not None:
    if st.sidebar.button("Upload to Database"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
        res = requests.post(f"{API_URL}/faults/upload-csv", files=files)
        if res.status_code == 200:
            st.sidebar.success(res.json()["message"])
        else:
            st.sidebar.error(f"Upload failed: {res.text}")

# --- MAIN AREA: ANALYTICS & CHARTS ---
st.header("📊 Live Tripping Analytics")
summary_res = requests.get(f"{API_URL}/faults/summary")

if summary_res.status_code == 200:
    summary = summary_res.json()
    total = summary.get("total_events", 0)
    st.metric(label="Total Logged Fault Events", value=total)

    if total > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Trips by Feeder")
            feeder_df = pd.DataFrame(
                list(summary["by_feeder"].items()), columns=["Feeder", "Trips"]
            ).set_index("Feeder")
            st.bar_chart(feeder_df)

        with col2:
            st.subheader("Trips by Protection Zone")
            zone_df = pd.DataFrame(
                list(summary["by_zone"].items()), columns=["Zone", "Trips"]
            ).set_index("Zone")
            st.bar_chart(zone_df)
    else:
        st.info("No faults in the database yet. Upload sample_faults.csv in the sidebar!")

# --- FAULT LOG TABLE ---
st.header("📋 Substation Fault Register")
faults_res = requests.get(f"{API_URL}/faults")
if faults_res.status_code == 200 and faults_res.json()["events"]:
    df = pd.DataFrame(faults_res.json()["events"])
    st.dataframe(df, use_container_width=True)

# --- AI SHIFT HANDOVER REPORT ---
st.header("🤖 AI Shift Handover & Root-Cause Report")
if st.button("Generate Shift Handover Report", type="primary"):
    with st.spinner("Analyzing 400kV tripping logs with Gemini AI..."):
        ai_res = requests.get(f"{API_URL}/faults/ai-report")
        if ai_res.status_code == 200:
            st.markdown(ai_res.json()["shift_handover_report"])
        else:
            st.error(f"Error: {ai_res.text}")