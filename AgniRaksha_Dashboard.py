import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import re

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="AgniRaksha | Fire Monitoring",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM DARK NEON THEME
# ==========================================
st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #070B1A, #10172D, #15112D); color: #F1F5FF; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #10172D, #171331); border-right: 1px solid #29365B; }
[data-testid="stHeader"] { background: rgba(7, 11, 26, 0.9); }
h1, h2, h3, h4 { color: #F4F7FF !important; }
p, label, span { color: #D5DDF5; }
.main-title { font-size: 38px; font-weight: 800; color: #FFFFFF; letter-spacing: 1px; }
.subtitle { color: #9BAEDB; font-size: 15px; margin-bottom: 25px; }
.section-title { color: #58D8FF; font-size: 23px; font-weight: 700; margin-top: 12px; margin-bottom: 15px; }
.metric-card { background: linear-gradient(135deg, #182443, #211B43); border: 1px solid #354B7D; border-radius: 15px; padding: 20px; min-height: 125px; box-shadow: 0 5px 20px rgba(0, 190, 255, 0.08); }
.metric-label { color: #A9B9E5; font-size: 14px; font-weight: 600; }
.metric-value { color: #FFFFFF; font-size: 29px; font-weight: 800; margin-top: 9px; }
.metric-icon { font-size: 23px; }
.info-card { background: #151E39; border: 1px solid #34466F; border-radius: 12px; padding: 16px; }
div[data-testid="stTabs"] button { color: #AFC8F5; font-weight: 700; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #58D8FF; border-bottom: 3px solid #58D8FF; }
.stButton button { background: linear-gradient(90deg, #087CF5, #803BFA); color: white; border: none; border-radius: 9px; }
hr { border-color: #28385E; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. COLOR SETTINGS FOR CHARTS
# ==========================================
COLORS = ["#19C7FF", "#8B5CF6", "#FF4D8D", "#00D6A3", "#FFB84D", "#477BFF"]
CHART_TEMPLATE = "plotly_dark"


def style_chart(fig, height=380):
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,20,42,0.6)",
        font=dict(color="#E5ECFF", family="Arial"),
        margin=dict(l=25, r=25, t=55, b=30),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    return fig


# ==========================================
# 4. SIDEBAR AND DATASET UPLOADER
# ==========================================
st.sidebar.markdown("<h1 style='color:#58D8FF;'>🔥 AgniRaksha</h1>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='color:#AABCE5;'>Smart Fire Monitoring Dashboard</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Browse Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload your uncleaned CSV dataset",
    type=["csv"],
    help="Select agniraksha_uncleaned_large_dataset.csv"
)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dashboard Sections")
st.sidebar.caption("Overview | Sensor Analytics")
st.sidebar.caption("Fire Analysis | Zone Monitoring")
st.sidebar.markdown("---")
st.sidebar.markdown("<p style='color:#58D8FF;'>AgniRaksha Data Analytics</p>", unsafe_allow_html=True)

if uploaded_file is None:
    st.markdown("<h1 class='main-title'>🔥 AgniRaksha Dashboard</h1>", unsafe_allow_html=True)
    st.info("Please upload your agniraksha_uncleaned_large_dataset.csv file using Browse Dataset in the sidebar.")
    st.stop()


# ==========================================
# 5. READ THE ACTUAL CSV DATASET
# ==========================================
try:
    try:
        raw_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        raw_df = pd.read_csv(uploaded_file, encoding="latin-1")
except Exception as e:
    st.error("Unable to read the CSV file: " + str(e))
    st.stop()


if raw_df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()


original_rows = len(raw_df)
original_columns = len(raw_df.columns)

# ==========================================
# 6. AUTOMATIC DATA CLEANING
# ==========================================
df = raw_df.copy()
df.columns = [str(col).strip() for col in df.columns]
df = df.dropna(axis=1, how="all")
df = df.drop_duplicates()
duplicates_removed = original_rows - len(df)
df = df.replace([np.inf, -np.inf], np.nan)

# Identify date/time columns
for col in df.columns:
    col_name = str(col).lower()
    if "timestamp" in col_name or "date" in col_name or "time" in col_name:
        converted = pd.to_datetime(df[col], errors="coerce")
        if converted.notna().sum() > 0:
            df[col] = converted

# Convert numeric-like columns
for col in df.columns:
    if pd.api.types.is_datetime64_any_dtype(df[col]):
        continue
    if df[col].dtype == "object":
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() >= max(1, int(len(df) * 0.80)):
            df[col] = converted

# Fill missing numeric values with median
for col in df.select_dtypes(include=[np.number]).columns:
    median_value = df[col].median()
    if pd.isna(median_value):
        df[col] = df[col].fillna(0)
    else:
        df[col] = df[col].fillna(median_value)

# Fill missing categorical values with mode
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col]):
        mode_value = df[col].mode()
        if len(mode_value) > 0:
            df[col] = df[col].fillna(mode_value.iloc[0])
        else:
            df[col] = df[col].fillna("Unknown")

# Fill missing datetime values
for col in df.columns:
    if pd.api.types.is_datetime64_any_dtype(df[col]):
        df[col] = df[col].ffill().bfill()

# ==========================================
# 7. IDENTIFY DATASET COLUMNS
# ==========================================
def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(possible_names):
    normalized_columns = {normalize_name(col): col for col in df.columns}
    for name in possible_names:
        key = normalize_name(name)
        if key in normalized_columns:
            return normalized_columns[key]
    return None


timestamp_col = find_column(["Timestamp", "Date", "Date Time", "Time"])
temperature_col = find_column(["Temperature (C)", "Temperature", "Temp"])
humidity_col = find_column(["Humidity (%)", "Humidity"])
smoke_col = find_column(["Smoke Index", "Smoke Level", "Smoke"])
gas_col = find_column(["Gas Index", "Gas Level", "Gas"])
flame_col = find_column(["Flame Detected", "Flame Detection", "Flame"])
fire_col = find_column(["Fire Status", "Fire Risk", "Fire Condition"])
sprinkler_col = find_column(["Sprinkler (Simulated)", "Sprinkler", "Sprinkler Status", "Suppression Status"])
zone_col = find_column(["Zone", "Location", "Area"])


# ==========================================
# 8. HELPER FUNCTIONS
# ==========================================
def metric_card(icon, label, value):
    st.markdown("""\n        <div class="metric-card">
            <div class="metric-icon">{}</div>
            <div class="metric-label">{}</div>
            <div class="metric-value">{}</div>
        </div>
        """.format(icon, label, value), unsafe_allow_html=True)



def create_pie_chart(column, title):
    if column is None:
        st.info("This column is not available in the uploaded dataset.")
        return
    counts = df[column].astype(str).value_counts()
    if counts.empty:
        st.info("No data available for this chart.")
        return
    fig = px.pie(names=counts.index, values=counts.values, title=title, color_discrete_sequence=COLORS, hole=0.48)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(style_chart(fig, 390), use_container_width=True)


def create_bar_chart(column, title, x_title):
    if column is None:
        st.info("This column is not available in the uploaded dataset.")
        return
    counts = df[column].astype(str).value_counts()
    fig = px.bar(
        x=counts.index, y=counts.values, title=title,
        labels={"x": x_title, "y": "Number of Records"},
        color=counts.values,
        color_continuous_scale=["#173A73", "#19C7FF", "#8B5CF6"]
    )
    st.plotly_chart(style_chart(fig, 370), use_container_width=True)


# ==========================================
# 9. DASHBOARD HEADER
# ==========================================
st.markdown("<div class='main-title'>🔥 AgniRaksha</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Smart Fire Detection and Suppression | Data Cleaning and Visualization Dashboard</div>", unsafe_allow_html=True)
st.markdown("---")


# ==========================================
# 10. KEY PERFORMANCE INDICATORS
# ==========================================
st.markdown("<div class='section-title'>📌 Dashboard Overview</div>", unsafe_allow_html=True)
fire_alert_count = 0
if fire_col is not None:
    fire_text = df[fire_col].astype(str).str.lower()
    fire_alert_count = int(fire_text.str.contains("fire|high|alert|emergency", regex=True).sum())
elif flame_col is not None:
    flame_values = pd.to_numeric(df[flame_col], errors="coerce").fillna(0)
    fire_alert_count = int((flame_values > 0).sum())
zone_count = df[zone_col].nunique() if zone_col is not None else 0
c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("📁", "Total Records", "{:,}".format(len(df)))
with c2:
    metric_card("🧹", "Duplicates Removed", "{:,}".format(duplicates_removed))
with c3:
    metric_card("📍", "Total Zones", str(zone_count))
with c4:
    metric_card("🔥", "Fire-related Records", "{:,}".format(fire_alert_count))
st.markdown("")

# ==========================================
# 11. SEPARATE DASHBOARD SECTIONS
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Overview", "📈 Sensor Analytics", "🔥 Fire Analysis", "📍 Zone Monitoring"])

# TAB 1: OVERVIEW
with tab1:
    st.markdown("<div class='section-title'>📊 Dataset Overview</div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Dataset Cleaning Summary")
        fig = go.Figure(data=[
            go.Bar(name="Original Records", x=["Records"], y=[original_rows], marker_color="#19C7FF"),
            go.Bar(name="Cleaned Records", x=["Records"], y=[len(df)], marker_color="#8B5CF6")
        ])
        fig.update_layout(barmode="group", title="Before and After Cleaning", xaxis_title="Dataset", yaxis_title="Number of Records")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with right:
        st.markdown("#### Available Dataset Categories")
        category_data = {
            "Category": ["Temperature", "Humidity", "Smoke", "Gas", "Flame", "Fire Status", "Sprinkler"],
            "Available": [temperature_col is not None, humidity_col is not None, smoke_col is not None, gas_col is not None, flame_col is not None, fire_col is not None, sprinkler_col is not None]
        }
        available_df = pd.DataFrame(category_data)
        fig = px.bar(available_df, x="Category", y="Available", title="Sensor and Status Fields", color="Available", color_discrete_map={True: "#19C7FF", False: "#FF4D8D"})
        fig.update_yaxes(tickvals=[0, 1], ticktext=["Unavailable", "Available"])
        st.plotly_chart(style_chart(fig), use_container_width=True)
    st.markdown("#### 📌 Dataset Information")
    st.markdown("""\n    <div class="info-card">
        <p>🟢 Dataset uploaded successfully</p>
        <p>🟢 Duplicate records removed</p>
        <p>🟢 Missing values handled</p>
        <p>🟢 Numeric and categorical fields processed</p>
        <p>🟢 Actual dataset used for visualization</p>
    </div>
    """, unsafe_allow_html=True)


# TAB 2: SENSOR ANALYTICS
with tab2:
    st.markdown("<div class='section-title'>📈 Sensor Analytics</div>", unsafe_allow_html=True)
    sensor_columns = [temperature_col, humidity_col, smoke_col, gas_col]
    sensor_columns = [col for col in sensor_columns if col is not None and pd.api.types.is_numeric_dtype(df[col])]
    if timestamp_col is not None and sensor_columns:
        plot_df = df.sort_values(timestamp_col)
        selected_sensor = st.selectbox("Select sensor for detailed analysis", sensor_columns)
        fig = px.line(plot_df, x=timestamp_col, y=selected_sensor, title=selected_sensor + " Trend", markers=True, color_discrete_sequence=["#19C7FF"])
        fig.update_traces(line=dict(width=3), marker=dict(size=6))
        st.plotly_chart(style_chart(fig, 430), use_container_width=True)
    elif sensor_columns:
        selected_sensor = st.selectbox("Select sensor", sensor_columns)
        fig = px.line(df, y=selected_sensor, title=selected_sensor + " Trend", markers=True, color_discrete_sequence=["#19C7FF"])
        st.plotly_chart(style_chart(fig, 430), use_container_width=True)
    else:
        st.info("No numeric sensor columns were found.")
    st.markdown("#### 🌡️ Sensor Distribution")
    distribution_columns = st.columns(2)
    for index, col in enumerate(sensor_columns):
        with distribution_columns[index % 2]:
            fig = px.histogram(df, x=col, title=col + " Distribution", color_discrete_sequence=[COLORS[index % len(COLORS)]], nbins=20)
            st.plotly_chart(style_chart(fig, 350), use_container_width=True)
    st.markdown("#### 🔗 Sensor Correlation Analysis")
    if len(sensor_columns) >= 2:
        corr = df[sensor_columns].corr()
        fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale=[[0, "#172554"], [0.5, "#19C7FF"], [1, "#8B5CF6"]], zmin=-1, zmax=1, text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(color="white", size=13)))
        fig.update_layout(title="Sensor Correlation Heatmap")
        st.plotly_chart(style_chart(fig, 420), use_container_width=True)
    else:
        st.info("At least two numeric sensor columns are required for correlation.")


# TAB 3: FIRE ANALYSIS
with tab3:
    st.markdown("<div class='section-title'>🔥 Fire Detection Analysis</div>", unsafe_allow_html=True)
    fire_left, fire_right = st.columns(2)
    with fire_left:
        st.markdown("#### Fire Status Distribution")
        create_pie_chart(fire_col, "Fire Status Distribution")
    with fire_right:
        st.markdown("#### Flame Detection Analysis")
        if flame_col is not None:
            create_bar_chart(flame_col, "Flame Detection Records", "Flame Detection")
        else:
            st.info("Flame detection column is not available.")
    st.markdown("#### 🚿 Sprinkler Activity")
    create_pie_chart(sprinkler_col, "Sprinkler Status Distribution")
    st.markdown("#### 🔥 Fire and Smoke Comparison")
    if fire_col is not None and smoke_col is not None and pd.api.types.is_numeric_dtype(df[smoke_col]):
        fig = px.box(df, x=fire_col, y=smoke_col, color=fire_col, title="Smoke Index Across Fire Status Categories", color_discrete_sequence=COLORS)
        st.plotly_chart(style_chart(fig, 420), use_container_width=True)
    elif flame_col is not None and smoke_col is not None and pd.api.types.is_numeric_dtype(df[smoke_col]):
        fig = px.box(df, x=flame_col, y=smoke_col, title="Smoke Index by Flame Detection", color_discrete_sequence=COLORS)
        st.plotly_chart(style_chart(fig, 420), use_container_width=True)
    else:
        st.info("Fire status and numeric smoke data are required for this comparison.")


# TAB 4: ZONE MONITORING
with tab4:
    st.markdown("<div class='section-title'>📍 Zone-wise Monitoring</div>", unsafe_allow_html=True)
    if zone_col is not None:
        zone_left, zone_right = st.columns(2)
        with zone_left:
            zone_counts = df[zone_col].astype(str).value_counts().reset_index()
            zone_counts.columns = ["Zone", "Records"]
            fig = px.bar(zone_counts, x="Zone", y="Records", title="Records by Zone", color="Records", color_continuous_scale=["#172554", "#19C7FF", "#8B5CF6"])
            st.plotly_chart(style_chart(fig), use_container_width=True)
        with zone_right:
            if temperature_col is not None:
                if pd.api.types.is_numeric_dtype(df[temperature_col]):
                    zone_temp = df.groupby(zone_col)[temperature_col].mean().reset_index()
                    fig = px.bar(zone_temp, x=zone_col, y=temperature_col, title="Average Temperature by Zone", color=temperature_col, color_continuous_scale=["#173A73", "#19C7FF", "#FF4D8D"])
                    st.plotly_chart(style_chart(fig), use_container_width=True)
                else:
                    st.info("Temperature column is not numeric.")
            else:
                st.info("Temperature column is not available.")
        st.markdown("#### 📊 Zone-wise Sensor Comparison")
        numeric_columns = [col for col in [temperature_col, humidity_col, smoke_col, gas_col] if col is not None and pd.api.types.is_numeric_dtype(df[col])]
        if numeric_columns:
            selected_zone_sensor = st.selectbox("Select sensor for zone comparison", numeric_columns, key="zone_sensor")
            zone_sensor_data = df.groupby(zone_col)[selected_zone_sensor].mean().reset_index()
            fig = px.bar(zone_sensor_data, x=zone_col, y=selected_zone_sensor, title=selected_zone_sensor + " by Zone", color=selected_zone_sensor, color_continuous_scale=["#172554", "#19C7FF", "#8B5CF6"])
            st.plotly_chart(style_chart(fig, 420), use_container_width=True)
        else:
            st.info("No numeric sensor columns available for zone comparison.")
    else:
        st.info("Zone column is not available in the uploaded dataset.")


# ==========================================
# 12. FOOTER
# ==========================================
st.markdown("---")
st.markdown("""\n<div style="text-align:center; padding:15px;">
    <h3 style="color:#58D8FF;">🔥 AgniRaksha</h3>
    <p style="color:#9BAEDB;">Smart Fire Detection and Suppression System</p>
    <p style="color:#7587B5; font-size:13px;">Developed using Python | Pandas | NumPy | Streamlit | Plotly</p>
    <p style="color:#7587B5; font-size:12px;">Data cleaning and visualization using uploaded dataset</p>
</div>
""", unsafe_allow_html=True)
