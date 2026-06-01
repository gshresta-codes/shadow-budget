import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

engine = create_engine(
    f"mysql+pymysql://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@"
    f"{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
)

# --- Page Config ---
st.set_page_config(
    page_title="Shadow Budget",
    page_icon="🏛️",
    layout="wide"
)

# --- Data Loading ---
@st.cache_data
def load_overview():
    return pd.read_sql("""
        SELECT 
            department_name_en,
            COUNT(*) as contract_count,
            ROUND(SUM(contract_value), 2) as total_spend,
            ROUND(AVG(contract_value), 2) as avg_contract_value,
            YEAR(contract_date) as contract_year
        FROM shadow_budget.stg_contracts
        WHERE YEAR(contract_date) BETWEEN 2015 AND 2025
        GROUP BY department_name_en, YEAR(contract_date)
    """, engine)

@st.cache_data
def load_anomalies():
    return pd.read_sql("""
        SELECT * FROM shadow_budget.anomaly_flags
        ORDER BY contract_value DESC
        LIMIT 10000
    """, engine)

@st.cache_data
def load_vendor_summary():
    return pd.read_sql("""
        SELECT * FROM shadow_budget.mart_vendor_summary
        ORDER BY total_spend DESC
        LIMIT 500
    """, engine)

@st.cache_data
def load_summary_stats():
    return pd.read_sql("""
        SELECT
            COUNT(*) as total_contracts,
            ROUND(SUM(contract_value), 2) as total_spend,
            COUNT(DISTINCT vendor_name_clean) as unique_vendors,
            COUNT(DISTINCT department_name_en) as unique_departments
        FROM shadow_budget.stg_contracts
    """, engine)

# --- Sidebar ---
st.sidebar.title("🏛️ Shadow Budget")
st.sidebar.markdown("Canadian Federal Procurement Monitor")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Anomaly Explorer", "Vendor Intelligence"]
)

# --- Load data ---
with st.spinner("Loading data..."):
    stats = load_summary_stats()
    overview_df = load_overview()
    anomaly_df = load_anomalies()
    vendor_df = load_vendor_summary()

# ==================
# PAGE 1: OVERVIEW
# ==================
if page == "Overview":
    st.title("🏛️ Shadow Budget")
    st.markdown("### Canadian Federal Procurement Transparency Monitor")
    st.markdown("---")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Contracts", f"{int(stats['total_contracts'].iloc[0]):,}")
    col2.metric("Total Spend", f"${stats['total_spend'].iloc[0]/1e9:.1f}B")
    col3.metric("Unique Vendors", f"{int(stats['unique_vendors'].iloc[0]):,}")
    col4.metric("Departments", f"{int(stats['unique_departments'].iloc[0]):,}")

    st.markdown("---")

    # Spend by year
    st.subheader("Federal Spending Over Time")
    yearly = overview_df.groupby('contract_year')['total_spend'].sum().reset_index()
    fig1 = px.line(
        yearly,
        x='contract_year',
        y='total_spend',
        title='Total Federal Contract Spend by Year',
        labels={'contract_year': 'Year', 'total_spend': 'Total Spend ($)'},
        markers=True
    )
    fig1.update_layout(yaxis_tickformat='$,.0f')
    st.plotly_chart(fig1, use_container_width=True)

    # Top departments
    st.subheader("Top 10 Departments by Total Spend")
    dept_spend = overview_df.groupby('department_name_en')['total_spend'].sum().reset_index()
    dept_spend = dept_spend.sort_values('total_spend', ascending=False).head(10)
    fig2 = px.bar(
        dept_spend,
        x='total_spend',
        y='department_name_en',
        orientation='h',
        title='Top 10 Departments by Spend',
        labels={'total_spend': 'Total Spend ($)', 'department_name_en': 'Department'},
        color='total_spend',
        color_continuous_scale='Blues'
    )
    fig2.update_layout(
    xaxis=dict(
        tickvals=[0, 50e9, 100e9, 150e9, 200e9],
        ticktext=['$0', '$50B', '$100B', '$150B', '$200B']
        ),
        yaxis={'categoryorder': 'total ascending'}
    )
    st.plotly_chart(fig2, use_container_width=True)

# =======================
# PAGE 2: ANOMALY EXPLORER
# =======================
elif page == "Anomaly Explorer":
    st.title("🚨 Anomaly Explorer")
    st.markdown("Contracts flagged as statistically unusual by rule-based and ML detection")
    st.markdown("---")

    # Anomaly KPIs
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Flagged", f"{len(anomaly_df):,}")
    col2.metric("High Value", f"{int(anomaly_df['flag_high_value'].sum()):,}")
    col3.metric("High Amendment", f"{int(anomaly_df['flag_high_amendment'].sum()):,}")
    col4.metric("Single Bid", f"{int(anomaly_df['flag_single_bid'].sum()):,}")
    col5.metric("ML Flagged", f"{int(anomaly_df['is_ml_anomaly'].sum()):,}")

    st.markdown("---")

    # Filters
    col1, col2 = st.columns(2)
    with col1:
        dept_filter = st.multiselect(
            "Filter by Department",
            options=sorted(anomaly_df['department_name_en'].dropna().unique()),
            default=[]
        )
    with col2:
        flag_filter = st.multiselect(
            "Filter by Flag Type",
            options=['High Value', 'High Amendment', 'Negative Value', 'Single Bid', 'ML Anomaly'],
            default=[]
        )

    filtered = anomaly_df.copy()
    if dept_filter:
        filtered = filtered[filtered['department_name_en'].isin(dept_filter)]
    if 'High Value' in flag_filter:
        filtered = filtered[filtered['flag_high_value'] == 1]
    if 'High Amendment' in flag_filter:
        filtered = filtered[filtered['flag_high_amendment'] == 1]
    if 'Negative Value' in flag_filter:
        filtered = filtered[filtered['flag_negative_value'] == 1]
    if 'Single Bid' in flag_filter:
        filtered = filtered[filtered['flag_single_bid'] == 1]
    if 'ML Anomaly' in flag_filter:
        filtered = filtered[filtered['is_ml_anomaly'] == 1]

    st.markdown(f"**Showing {len(filtered):,} flagged contracts**")

    # Anomaly breakdown chart
    flag_counts = {
        'High Value': int(anomaly_df['flag_high_value'].sum()),
        'High Amendment': int(anomaly_df['flag_high_amendment'].sum()),
        'Negative Value': int(anomaly_df['flag_negative_value'].sum()),
        'Single Bid': int(anomaly_df['flag_single_bid'].sum()),
        'ML Anomaly': int(anomaly_df['is_ml_anomaly'].sum())
    }
    fig3 = px.bar(
        x=list(flag_counts.keys()),
        y=list(flag_counts.values()),
        title='Anomaly Breakdown by Type',
        labels={'x': 'Flag Type', 'y': 'Count'},
        color=list(flag_counts.values()),
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Flagged contracts table
    st.subheader("Flagged Contracts")
    display_cols = [
        'reference_number', 'vendor_name_clean', 'department_name_en',
        'contract_value', 'amendment_value', 'flag_reasons'
    ]
    available_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(
        filtered[available_cols].reset_index(drop=True),
        use_container_width=True,
        height=400
    )

# ==========================
# PAGE 3: VENDOR INTELLIGENCE
# ==========================
elif page == "Vendor Intelligence":
    st.title("🏢 Vendor Intelligence")
    st.markdown("Vendor spending patterns, concentration risk, and amendment behaviour")
    st.markdown("---")

    # Top vendors chart
    st.subheader("Top 20 Vendors by Total Spend")
    top_vendors = vendor_df.head(20)
    fig4 = px.bar(
        top_vendors,
        x='total_spend',
        y='vendor_name_clean',
        orientation='h',
        title='Top 20 Vendors by Total Spend',
        labels={'total_spend': 'Total Spend ($)', 'vendor_name_clean': 'Vendor'},
        color='total_spend',
        color_continuous_scale='Greens'
    )
    fig4.update_layout(
    xaxis=dict(
        tickvals=[0, 10e9, 20e9, 30e9, 40e9],
        ticktext=['$0', '$10B', '$20B', '$30B', '$40B']
        ),
        yaxis={'categoryorder': 'total ascending'}
    )
    st.plotly_chart(fig4, use_container_width=True)

    col1, col2 = st.columns(2)

    # Amendment rate
    with col1:
        st.subheader("Highest Amendment Rates")
        high_amendments = vendor_df[vendor_df['total_contracts'] >= 5].nlargest(10, 'amendment_rate_pct')
        fig5 = px.bar(
            high_amendments,
            x='amendment_rate_pct',
            y='vendor_name_clean',
            orientation='h',
            title='Top 10 Vendors by Amendment Rate (min 5 contracts)',
            labels={'amendment_rate_pct': 'Amendment Rate (%)', 'vendor_name_clean': 'Vendor'},
            color='amendment_rate_pct',
            color_continuous_scale='Oranges'
        )
        fig5.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig5, use_container_width=True)

    # Departments served
    with col2:
        st.subheader("Vendors Across Most Departments")
        multi_dept = vendor_df.nlargest(10, 'departments_served')
        fig6 = px.bar(
            multi_dept,
            x='departments_served',
            y='vendor_name_clean',
            orientation='h',
            title='Top 10 Vendors Spanning Most Departments',
            labels={'departments_served': 'Departments Served', 'vendor_name_clean': 'Vendor'},
            color='departments_served',
            color_continuous_scale='Purples'
        )
        fig6.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig6, use_container_width=True)

    # Full vendor table
    st.subheader("Full Vendor Summary")
    st.dataframe(
        vendor_df[[
            'vendor_name_clean', 'total_contracts', 'total_spend',
            'avg_contract_value', 'amendment_rate_pct', 'departments_served'
        ]].reset_index(drop=True),
        use_container_width=True,
        height=400
    )