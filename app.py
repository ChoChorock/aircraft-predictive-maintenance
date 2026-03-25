import streamlit as st
import pandas as pd 
import numpy as np
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

#Load data and models
df  = pd.read_csv('predicted_data.csv')
model = joblib.load('anomaly_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title = "Aircraf Engine Monitor", page_icon="✈️", layout="wide")

st.title("✈️ Aircraft Engine Predictive Maintenance")
st.markdown("Real-time anomaly  detection using NASA C-Maps sensor data")


#Sidebar 
st.sidebar.header("🔧 Engine Selector")
engine_id = st.sidebar.selectbox("Select Engine ID", sorted(df['engine_id'].unique()))
engine_df = df[df["engine_id"] == engine_id]

# TOP KPI cards
col1,  col2, col3, col4 = st.columns(4)
max_cycle = engine_df['cycle'].max()
rul = engine_df['RUL'].min()
anomaly_count = engine_df['predicted_anomaly'].sum()
risk = engine_df['anomaly_score'].mean()


with col1:
    st.metric("🔄 Total Cycles", max_cycle)
with col2:
    st.metric("⏳ Remaining Useful Life", f"{int(rul)} cycle") 
with col3:
    st.metric("⚠️ Anomalies Detected",anomaly_count)
with col4:
    risk_label = "🔴 HIGH " if risk > 0 else "🟢 NORMAL"
    st.metric("🎯 Risk Level",risk_label)

st.divider()

#---Sensor trends
st.subheader(f"📡 Sensor Reading  - Engine {engine_id}")
sensor_cols = [c for c in df.columns if 'sensor' in c]
selected_sensor = st.selectbox("Select Sensor", sensor_cols)

fig = go.Figure()
fig.add_trace(go.Scatter(x=engine_df['cycle'], y = engine_df[selected_sensor], mode='lines', name=selected_sensor, line=dict(color='steelblue', width=2)))


#Highlight anomaly zone
anomaly_cycle = engine_df[engine_df['predicted_anomaly'] == 1]['cycle']
if len(anomaly_cycle) > 0:
    fig.add_vrect(
        x0=anomaly_cycle.min(), x1=anomaly_cycle.max(),
        fillcolor = 'red', opacity=0.2,
        annotation_text="⚠️ Danger Zone",
        annotation_position="top left"
    )
fig.update_layout(
    xaxis_title = "Flight Cycle",
    yaxis_title = "Sensor Value",
    height=400
)

st.plotly_chart(fig, use_container_width= True)
st.divider()

#Fleek risk Overview
st.subheader("🛩️ Fleet-Wide Risk Overview")
engine_risk = df.groupby('engine_id').agg(risk_score = ('anomaly_score', 'mean'),rul=('RUL', 'min'),anomalies=('predicted_anomaly','sum')).reset_index()

fig2 = px.bar(
    engine_risk.sort_values('risk_score', ascending=False).head(20),
    x='engine_id', y='risk_score',
    color='risk_score',
    color_continuous_scale='rdylgn_r',
    title = 'Top 20 Highet Risk Engines',
    labels = {'Engine_id': 'Engine ID', 'risk_score':'Risk Score'}
)
st.plotly_chart(fig2, use_container_width=True)
st.divider()
#--- RUL vs Risk scatter
st.subheader("📊 RUL vs Risk Score (All Engines)")
fig3 = px.scatter(
    engine_risk, x='rul', y='risk_score',color='anomalies', size='anomalies',
    hover_data = ['engine_id'],
    color_continuous_scale='Reds',
    labels={'rul':'Remaining Useful Life',
            'risk_score':'Risk Score', 
            'anomalies':'Anomaly Count'},
            title='Engines with Low RUL tend to have Higher Risk'
)
st.plotly_chart(fig3, use_container_width=True)
st.divider()

#----Raw data table
st.subheader(f"📋 Engine {engine_id} - Last 10 Readings")
display_cols = ['cycle', 'RUL', 'predicted_anomaly', 'anomaly_score'] + sensor_cols[:5]
st.dataframe(
    engine_df[display_cols].tail(10).style.applymap(
        lambda x: 'backround-color: #ffcccc' if x == 1 else ' ', subset=['predicted_anomaly'] 
    ),
    use_container_width=True
)