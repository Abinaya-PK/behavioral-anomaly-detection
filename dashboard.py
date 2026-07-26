"""
SOC Analyst Dashboard (Streamlit)
Run with: streamlit run dashboard.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Behavioral Anomaly SOC Dashboard", layout="wide")

@st.cache_data
def load():
    df = pd.read_csv("scored_events.csv", parse_dates=["timestamp"])
    return df

df = load()

st.title("🛡️ Behavioral Anomaly Detection — Analyst Console")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total events", f"{len(df):,}")
col2.metric("Active alerts", f"{df['alert'].sum():,}")
col3.metric("Cold-start entities", f"{df['is_cold_start'].sum():,}")
col4.metric("Avg risk score", f"{df['risk_score'].mean():.1f}")

st.markdown("---")

# --- Ranked alert queue ---
st.subheader("🔺 Ranked Alert Queue (top risk first)")
type_filter = st.multiselect("Filter by predicted type", sorted(df["predicted_type"].unique()),
                              default=[t for t in df["predicted_type"].unique() if t != "benign"])
budget = st.slider("Analyst alert budget (top N by risk score)", 10, 500, 100)

view = df[df["predicted_type"].isin(type_filter)].nlargest(budget, "risk_score")
st.dataframe(
    view[["timestamp","entity_id","entity_type","predicted_type","risk_score","reason","source_ip","resource_accessed"]]
    .sort_values("risk_score", ascending=False),
    use_container_width=True, height=350
)

st.markdown("---")
c1, c2 = st.columns(2)
with c1:
    st.subheader("Alert type breakdown")
    counts = df[df["alert"]]["predicted_type"].value_counts().reset_index()
    counts.columns = ["type","count"]
    st.plotly_chart(px.bar(counts, x="type", y="count", color="type"), use_container_width=True)
with c2:
    st.subheader("Risk score distribution")
    st.plotly_chart(px.histogram(df, x="risk_score", nbins=50, color="alert"), use_container_width=True)

st.markdown("---")

# --- Entity drill-down ---
st.subheader("🔍 Entity history view")
entity = st.selectbox("Select entity_id", sorted(df["entity_id"].unique()))
ehist = df[df["entity_id"] == entity].sort_values("timestamp")
st.write(f"**{len(ehist)}** events | **{ehist['alert'].sum()}** flagged | entity type: {ehist['entity_type'].iloc[0]}")
st.plotly_chart(px.line(ehist, x="timestamp", y="risk_score", markers=True,
                         title=f"Risk score over time — {entity}"), use_container_width=True)
st.dataframe(ehist[["timestamp","predicted_type","risk_score","reason","resource_accessed","source_ip"]],
             use_container_width=True, height=250)

st.caption("Risk score = normalized IsolationForest anomaly score, blended with a cold-start uncertainty premium. "
           "'reason' = the dominant rule-based signal that drove classification (explainability layer).")
