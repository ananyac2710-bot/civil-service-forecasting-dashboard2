import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import xgboost as xgb  # <-- NEW IMPORT
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

@st.cache_data
def load_and_clean_data(filepath):
    df = pd.read_csv(filepath, low_memory=False)
    
    date_cols = ['Published Date', 'Established Date', 'Anniversary Date', 'Extension Date']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        
    credit_cols = ['Veteran Credit', 'Parent Lgy Credit', 'Sibling Lgy Credit', 'Residency Credit']
    for col in credit_cols:
        df[col] = df[col].notna().astype(int)
        
    if 'List Div Code' in df.columns:
        df = df.drop(columns=['List Div Code'])

    df['Established_Year'] = df['Established Date'].dt.year
    df['Established_Month'] = df['Established Date'].dt.month
    df['Year_Month'] = df['Established Date'].dt.to_period('M').dt.to_timestamp()
    
    df['List_Active_Days'] = (df['Anniversary Date'] - df['Established Date']).dt.days
    
    def categorize_job(title):
        if not isinstance(title, str):
            return "Other"
        title = title.upper()
        if any(x in title for x in ['POLICE', 'FIRE', 'CORRECTION', 'SAFETY', 'TRAFFIC', 'EMERGENCY']):
            return 'Public Safety & Law Enforcement'
        elif any(x in title for x in ['TRAIN', 'BUS', 'TRANSIT', 'TRACK', 'CONDUCTOR', 'BRIDGE', 'TUNNEL']):
            return 'Transit & Transportation'
        elif any(x in title for x in ['ADMINISTRATIVE', 'CLERK', 'MANAGER', 'SPECIALIST', 'ASSOCIATE']):
            return 'Administration & Management'
        elif any(x in title for x in ['SANITATION']):
            return 'Sanitation & Public Works'
        elif any(x in title for x in ['ENGINEER', 'TECHNICIAN', 'ELECTRICIAN', 'MECHANIC']):
            return 'Engineering & Maintenance'
        else:
            return 'Other'
            
    df['Job_Family'] = df['List Title Desc'].apply(categorize_job)
    df = df.dropna(subset=['Established Date'])
    
    return df

# --- DASHBOARD UI SETUP ---
st.set_page_config(page_title="Civil Service Analytics", layout="wide")
st.title("Civil Service Exam Performance & Hiring Dashboard")
st.markdown("Analyzing candidate performance, credit impact, and historical hiring trends.")

df_clean = load_and_clean_data("data.zip")

st.subheader("Data Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Candidates", f"{len(df_clean):,}")
col2.metric("Total Unique Exams", f"{df_clean['Exam No'].nunique():,}")
col3.metric("Average Exam Score", f"{df_clean['Adj. FA'].mean():.2f}")


# --- EXPLORATORY DATA ANALYSIS & FORECASTING ---
st.markdown("---")
st.header("Exploratory Data Analysis")

tab1, tab2, tab3, tab4 = st.tabs(["Score Distributions", "Hiring Trends", "Job Families", "Model Comparison: Prophet vs XGBoost"])

with tab1:
    st.subheader("Distribution of Exam Scores")
    fig_hist = px.histogram(
        df_clean, x="Adj. FA", nbins=50, 
        title="Adjusted Final Average (Scores)",
        labels={"Adj. FA": "Final Score"},
        color_discrete_sequence=['#4B8BBE']
    )
    fig_hist.update_traces(marker_line_width=1, marker_line_color="black")
    st.plotly_chart(fig_hist, use_container_width=True)

with tab2:
    st.subheader("Candidate Volume Over Time")
    trend_data = df_clean.groupby('Year_Month').size().reset_index(name='Candidate Count')
    fig_trend = px.line(
        trend_data, x="Year_Month", y="Candidate Count", 
        title="Monthly Candidates (Established Lists)",
        markers=True, line_shape="spline"
    )
    st.plotly_chart(fig_trend, use_container_width=True)

with tab3:
    st.subheader("Candidates by Job Family")
    job_counts = df_clean['Job_Family'].value_counts().reset_index()
    job_counts.columns = ['Job Family', 'Count']
    fig_bar = px.bar(
        job_counts, x='Count', y='Job Family', orientation='h',
        title="Total Candidates per Job Family", color='Job Family'
    )
    fig_bar.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_bar, use_container_width=True)

with tab4:
    st.subheader("Predictive Analytics: Prophet vs. XGBoost")
    st.markdown("Comparing a structural additive model (Prophet) against a tree-based machine learning model (XGBoost). Models are evaluated using a 12-month holdout set before forecasting the next 24 months.")
    
    # --- 1. Base Data Prep ---
    monthly_data = df_clean.groupby('Year_Month').size().reset_index(name='Count')
    min_date = monthly_data['Year_Month'].min()
    max_date = monthly_data['Year_Month'].max()
    all_months = pd.date_range(start=min_date, end=max_date, freq='MS')
    monthly_data = monthly_data.set_index('Year_Month').reindex(all_months, fill_value=0).reset_index()
    monthly_data.columns = ['ds', 'y']
    
    # --- 2. Train/Test Split (Hold out the last 12 months for evaluation) ---
    train = monthly_data.iloc[:-12].copy()
    test = monthly_data.iloc[-12:].copy()
    
    # --- 3. Prophet Model (Evaluation & Forecast) ---
    # Train on training set to calculate metrics
    m_eval = Prophet(seasonality_mode='additive', yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m_eval.fit(train)
    prophet_test_pred = m_eval.predict(test[['ds']])['yhat'].clip(lower=0)
    
    # Train on FULL dataset for the actual future forecast
    m_full = Prophet(seasonality_mode='additive', yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m_full.fit(monthly_data)
    future_prophet = m_full.make_future_dataframe(periods=24, freq='MS')
    forecast_prophet = m_full.predict(future_prophet)
    forecast_prophet['yhat'] = forecast_prophet['yhat'].clip(lower=0)
    forecast_prophet['yhat_lower'] = forecast_prophet['yhat_lower'].clip(lower=0)
    
    # --- 4. XGBoost Model (Evaluation & Forecast) ---
    df_xgb = monthly_data.copy()
    df_xgb['year'] = df_xgb['ds'].dt.year
    df_xgb['month'] = df_xgb['ds'].dt.month
    df_xgb['lag_1'] = df_xgb['y'].shift(1)
    df_xgb['lag_12'] = df_xgb['y'].shift(12)
    df_xgb = df_xgb.dropna()
    
    # Split engineered XGBoost data
    xgb_train = df_xgb[df_xgb['ds'] <= train['ds'].max()]
    xgb_test = df_xgb[df_xgb['ds'] > train['ds'].max()]
    
    model_xgb_eval = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model_xgb_eval.fit(xgb_train[['year', 'month', 'lag_1', 'lag_12']], xgb_train['y'])
    xgb_test_pred = model_xgb_eval.predict(xgb_test[['year', 'month', 'lag_1', 'lag_12']]).clip(min=0)
    
    # Train on FULL dataset for actual future forecast
    model_xgb_full = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model_xgb_full.fit(df_xgb[['year', 'month', 'lag_1', 'lag_12']], df_xgb['y'])
    
    future_dates = pd.date_range(start=max_date + pd.DateOffset(months=1), periods=24, freq='MS')
    future_xgb = pd.DataFrame({'ds': future_dates})
    future_xgb['year'] = future_xgb['ds'].dt.year
    future_xgb['month'] = future_xgb['ds'].dt.month
    
    last_known = df_xgb['y'].values
    xgb_predictions = []
    
    for i in range(24):
        lag_1 = xgb_predictions[-1] if i > 0 else last_known[-1]
        lag_12 = xgb_predictions[i-12] if i >= 12 else last_known[-(12-i)]
        x_pred = pd.DataFrame({'year': [future_xgb.loc[i, 'year']], 'month': [future_xgb.loc[i, 'month']], 'lag_1': [lag_1], 'lag_12': [lag_12]})
        pred = max(0, float(model_xgb_full.predict(x_pred)[0]))
        xgb_predictions.append(pred)
        
    future_xgb['yhat_xgb'] = xgb_predictions
    
    # --- 5. Calculate Metrics ---
    # RMSE
    rmse_prophet = np.sqrt(mean_squared_error(test['y'], prophet_test_pred))
    rmse_xgb = np.sqrt(mean_squared_error(xgb_test['y'], xgb_test_pred))
    
    # MAPE (Adding an epsilon of 1 to avoid division by zero)
    epsilon = 1
    mape_prophet = np.mean(np.abs((test['y'].values - prophet_test_pred.values) / (test['y'].values + epsilon))) * 100
    mape_xgb = np.mean(np.abs((xgb_test['y'].values - xgb_test_pred) / (xgb_test['y'].values + epsilon))) * 100

    # --- 6. Display Metrics UI ---
    st.markdown("### Model Evaluation (12-Month Holdout)")
    met_col1, met_col2 = st.columns(2)
    with met_col1:
        st.info(f"**Prophet Model**\n\nRMSE: **{rmse_prophet:,.0f}**\n\nMAPE: **{mape_prophet:.1f}%**")
    with met_col2:
        st.success(f"**XGBoost Model**\n\nRMSE: **{rmse_xgb:,.0f}**\n\nMAPE: **{mape_xgb:.1f}%**")
        
    # --- 7. Plotly Visualization ---
    fig_forecast = go.Figure()
    
    # Actuals
    fig_forecast.add_trace(go.Scatter(
        x=monthly_data['ds'], y=monthly_data['y'], 
        mode='markers', name='Actual Candidates',
        marker=dict(color='#1F77B4', size=5)
    ))
    
    # Prophet Trend
    fig_forecast.add_trace(go.Scatter(
        x=forecast_prophet['ds'], y=forecast_prophet['yhat'], 
        mode='lines', name='Prophet Forecast',
        line=dict(color='#FF4B4B', width=2)
    ))
    
    # XGBoost Trend
    fig_forecast.add_trace(go.Scatter(
        x=future_xgb['ds'], y=future_xgb['yhat_xgb'], 
        mode='lines', name='XGBoost Forecast',
        line=dict(color='#2ECC71', width=3, dash='dot')
    ))
    
    fig_forecast.update_layout(
        title="Predictive Models Comparison: Prophet vs XGBoost",
        xaxis_title="Date", yaxis_title="Number of Candidates",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    st.plotly_chart(fig_forecast, use_container_width=True)