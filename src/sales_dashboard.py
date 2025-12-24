"""
Sales Analytics Dashboard
=========================
Interactive Streamlit dashboard for sales analytics and forecasting.

Run with: streamlit run src/sales_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import joblib
from pathlib import Path
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Sales Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    /* Main header styling */
    .main-header {
           font-size: 2.5rem;
           font-weight: 700;
           color: #B3D1FF;
           text-align: center;
           padding: 1rem 0;
           border-bottom: 3px solid #2E86AB;
           margin-bottom: 1rem;
    }
    
    /* Metric card styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    /* Section headers */
    .section-header {
           font-size: 1.3rem;
           font-weight: 600;
           color: #B3D1FF;
           border-left: 4px solid #2E86AB;
           padding-left: 10px;
           margin: 1.5rem 0 1rem 0;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f8f9fa;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 1rem;
        color: #666;
        font-size: 0.8rem;
        border-top: 1px solid #eee;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING
# ============================================================================

@st.cache_data(ttl=300)
def load_data():
    """Load all data from SQLite database."""
    project_dir = Path(__file__).parent.parent
    db_path = project_dir / "data" / "processed" / "sales.db"
    
    conn = sqlite3.connect(db_path)
    
    # Load all tables
    transactions = pd.read_sql("SELECT * FROM transactions", conn)
    daily_summary = pd.read_sql("SELECT * FROM daily_summary ORDER BY Date", conn)
    monthly_summary = pd.read_sql("SELECT * FROM monthly_summary ORDER BY YearMonth", conn)
    customer_summary = pd.read_sql("SELECT * FROM customer_summary", conn)
    product_summary = pd.read_sql("SELECT * FROM product_summary ORDER BY TotalRevenue DESC", conn)
    
    conn.close()
    
    # Convert date columns
    transactions['Date'] = pd.to_datetime(transactions['Date'])
    transactions['InvoiceDate'] = pd.to_datetime(transactions['InvoiceDate'])
    daily_summary['Date'] = pd.to_datetime(daily_summary['Date'])
    
    return {
        'transactions': transactions,
        'daily_summary': daily_summary,
        'monthly_summary': monthly_summary,
        'customer_summary': customer_summary,
        'product_summary': product_summary
    }

@st.cache_resource
def load_forecast_model():
    """Load the trained forecasting model."""
    project_dir = Path(__file__).parent.parent
    model_path = project_dir / "models" / "sales_forecast_model.pkl"
    
    if model_path.exists():
        return joblib.load(model_path)
    return None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def format_currency(value):
    """Format number as currency."""
    if abs(value) >= 1_000_000:
        return f"${value/1_000_000:.2f}M"
    elif abs(value) >= 1_000:
        return f"${value/1_000:.1f}K"
    else:
        return f"${value:.2f}"

def format_number(value):
    """Format number with commas."""
    return f"{value:,.0f}"

def calculate_yoy_growth(df):
    """Calculate Year-over-Year growth."""
    if len(df) < 2:
        return 0
    
    # Get current and previous period revenue
    monthly = df.groupby(df['Date'].dt.to_period('M'))['Revenue'].sum()
    if len(monthly) >= 2:
        current = monthly.iloc[-1]
        previous = monthly.iloc[-2]
        if previous > 0:
            return ((current - previous) / previous) * 100
    return 0

def generate_forecast(model_data, last_data, days=30):
    """Generate forecast for next N days."""
    if model_data is None:
        return None
    
    model = model_data['model']
    scaler = model_data.get('scaler')
    feature_cols = model_data['feature_cols']
    
    last_date = last_data['Date'].max()
    revenue_history = last_data['Revenue'].values.tolist()
    
    forecasts = []
    
    for i in range(days):
        next_date = last_date + timedelta(days=i+1)
        
        features = {}
        features['DayOfWeek'] = next_date.weekday()
        features['Month'] = next_date.month
        features['DayOfMonth'] = next_date.day
        features['WeekOfYear'] = next_date.isocalendar()[1]
        features['Quarter'] = (next_date.month - 1) // 3 + 1
        features['IsWeekend'] = 1 if next_date.weekday() >= 5 else 0
        features['DaysSinceStart'] = (next_date - last_data['Date'].min()).days
        
        features['Revenue_Lag1'] = revenue_history[-1] if len(revenue_history) >= 1 else 0
        features['Revenue_Lag7'] = revenue_history[-7] if len(revenue_history) >= 7 else revenue_history[0]
        features['Revenue_Lag14'] = revenue_history[-14] if len(revenue_history) >= 14 else revenue_history[0]
        features['Revenue_Lag30'] = revenue_history[-30] if len(revenue_history) >= 30 else revenue_history[0]
        
        last_7 = revenue_history[-7:] if len(revenue_history) >= 7 else revenue_history
        features['Revenue_MA7'] = np.mean(last_7)
        features['Revenue_MA30'] = np.mean(revenue_history[-30:]) if len(revenue_history) >= 30 else np.mean(revenue_history)
        features['Revenue_Std7'] = np.std(last_7) if len(last_7) > 1 else 0
        features['Revenue_Min7'] = np.min(last_7)
        features['Revenue_Max7'] = np.max(last_7)
        
        features['Orders_Lag1'] = last_data['Orders'].iloc[-1]
        features['Customers_Lag1'] = last_data['Customers'].iloc[-1]
        features['Quantity'] = last_data['Quantity'].iloc[-1]
        features['Orders'] = last_data['Orders'].iloc[-1]
        features['Customers'] = last_data['Customers'].iloc[-1]
        features['Products'] = last_data['Products'].iloc[-1]
        
        features['DayOfWeek_Sin'] = np.sin(2 * np.pi * features['DayOfWeek'] / 7)
        features['DayOfWeek_Cos'] = np.cos(2 * np.pi * features['DayOfWeek'] / 7)
        features['Month_Sin'] = np.sin(2 * np.pi * features['Month'] / 12)
        features['Month_Cos'] = np.cos(2 * np.pi * features['Month'] / 12)
        
        X_forecast = pd.DataFrame([features])[feature_cols]
        
        if scaler is not None:
            X_forecast = scaler.transform(X_forecast)
        
        pred = max(0, model.predict(X_forecast)[0])
        
        forecasts.append({
            'Date': next_date,
            'Forecast': pred,
            'Lower': pred * 0.8,
            'Upper': pred * 1.2
        })
        
        revenue_history.append(pred)
    
    return pd.DataFrame(forecasts)

# ============================================================================
# SIDEBAR
# ============================================================================

def render_sidebar(data):
    """Render the sidebar with filters."""
    st.sidebar.markdown("## 🎛️ Filters")
    
    transactions = data['transactions']
    
    # Date range filter
    st.sidebar.markdown("### 📅 Date Range")
    min_date = transactions['Date'].min().date()
    max_date = transactions['Date'].max().date()
    
    date_range = st.sidebar.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Product category filter
    st.sidebar.markdown("### 📦 Product Category")
    categories = ['All'] + sorted(transactions['ProductCategory'].unique().tolist())
    selected_category = st.sidebar.selectbox("Select category", categories)
    
    # Customer segment filter
    st.sidebar.markdown("### 👥 Customer Segment")
    segments = ['All'] + sorted(transactions['CustomerSegment'].unique().tolist())
    selected_segment = st.sidebar.selectbox("Select segment", segments)
    
    # View type
    st.sidebar.markdown("### 📊 Chart View")
    view_type = st.sidebar.radio("Time aggregation", ['Daily', 'Weekly', 'Monthly'])
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.info(
        "This dashboard provides interactive sales analytics "
        "with forecasting capabilities powered by machine learning."
    )
    
    return {
        'date_range': date_range,
        'category': selected_category,
        'segment': selected_segment,
        'view_type': view_type
    }

# ============================================================================
# MAIN CONTENT
# ============================================================================

def render_header():
    """Render the dashboard header."""
    col1, col2, col3 = st.columns([1, 3, 1])
    
    with col2:
        st.markdown('<h1 class="main-header">📊 Sales Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    # with col3:
    #     st.markdown(f"**Last Updated:**  \n{datetime.now().strftime('%Y-%m-%d %H:%M')}")

def render_metrics(data, filters):
    """Render the key metrics cards."""
    transactions = data['transactions']
    
    # Apply filters
    df = transactions.copy()
    if len(filters['date_range']) == 2:
        start_date, end_date = filters['date_range']
        df = df[(df['Date'].dt.date >= start_date) & (df['Date'].dt.date <= end_date)]
    
    if filters['category'] != 'All':
        df = df[df['ProductCategory'] == filters['category']]
    
    if filters['segment'] != 'All':
        df = df[df['CustomerSegment'] == filters['segment']]
    
    # Calculate metrics
    total_revenue = df[df['Revenue'] > 0]['Revenue'].sum()
    total_transactions = df['InvoiceNo'].nunique()
    avg_order_value = total_revenue / total_transactions if total_transactions > 0 else 0
    yoy_growth = calculate_yoy_growth(df)
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="💰 Total Revenue",
            value=format_currency(total_revenue),
            delta=f"{yoy_growth:+.1f}% MoM"
        )
    
    with col2:
        st.metric(
            label="📦 Total Transactions",
            value=format_number(total_transactions),
            delta=None
        )
    
    with col3:
        st.metric(
            label="🛒 Avg Order Value",
            value=f"${avg_order_value:.2f}",
            delta=None
        )
    
    with col4:
        growth_color = "normal" if yoy_growth >= 0 else "inverse"
        st.metric(
            label="📈 MoM Growth",
            value=f"{yoy_growth:+.1f}%",
            delta=None
        )
    
    return df

def render_revenue_chart(data, filters, filtered_df):
    """Render the revenue over time chart."""
    st.markdown('<p class="section-header">📈 Revenue Over Time</p>', unsafe_allow_html=True)
    
    daily = data['daily_summary'].copy()
    
    # Apply date filter
    if len(filters['date_range']) == 2:
        start_date, end_date = filters['date_range']
        daily = daily[(daily['Date'].dt.date >= start_date) & (daily['Date'].dt.date <= end_date)]
    
    # Aggregate based on view type
    if filters['view_type'] == 'Weekly':
        daily['Period'] = daily['Date'].dt.to_period('W').dt.start_time
        agg_data = daily.groupby('Period').agg({
            'Revenue': 'sum',
            'Orders': 'sum',
            'Customers': 'sum'
        }).reset_index()
        agg_data.columns = ['Date', 'Revenue', 'Orders', 'Customers']
    elif filters['view_type'] == 'Monthly':
        daily['Period'] = daily['Date'].dt.to_period('M').dt.start_time
        agg_data = daily.groupby('Period').agg({
            'Revenue': 'sum',
            'Orders': 'sum',
            'Customers': 'sum'
        }).reset_index()
        agg_data.columns = ['Date', 'Revenue', 'Orders', 'Customers']
    else:
        agg_data = daily[['Date', 'Revenue', 'Revenue_MA7', 'Orders', 'Customers']].copy()
    
    # Create chart
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=agg_data['Date'],
        y=agg_data['Revenue'],
        mode='lines',
        name='Revenue',
        line=dict(color='#2E86AB', width=2),
        fill='tozeroy',
        fillcolor='rgba(46, 134, 171, 0.1)'
    ))
    
    if filters['view_type'] == 'Daily' and 'Revenue_MA7' in agg_data.columns:
        fig.add_trace(go.Scatter(
            x=agg_data['Date'],
            y=agg_data['Revenue_MA7'],
            mode='lines',
            name='7-Day Moving Avg',
            line=dict(color='#E94F37', width=2, dash='dash')
        ))
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Revenue ($)",
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=30, b=0),
        height=400
    )
    
    st.plotly_chart(fig, key="revenue_chart")

def render_forecast_chart(data, model_data):
    """Render the sales forecast chart."""
    st.markdown('<p class="section-header">🔮 Sales Forecast</p>', unsafe_allow_html=True)
    
    daily = data['daily_summary'].copy()
    
    # Generate forecast
    forecast_df = generate_forecast(model_data, daily, days=30)
    
    if forecast_df is None:
        st.warning("Forecast model not available. Run sales_forecast.py first.")
        return
    
    # Create chart
    fig = go.Figure()
    
    # Historical data (last 60 days)
    historical = daily.tail(60)
    
    fig.add_trace(go.Scatter(
        x=historical['Date'],
        y=historical['Revenue'],
        mode='lines',
        name='Historical Revenue',
        line=dict(color='#2E86AB', width=2)
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'],
        y=forecast_df['Forecast'],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#28A745', width=2, dash='dash'),
        marker=dict(size=6)
    ))
    
    # Confidence interval
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df['Date'], forecast_df['Date'][::-1]]),
        y=pd.concat([forecast_df['Upper'], forecast_df['Lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(40, 167, 69, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='Confidence Interval (±20%)',
        showlegend=True
    ))
    
    # Add vertical line at forecast start
    forecast_start = historical['Date'].max()
    fig.add_shape(
        type="line",
        x0=forecast_start,
        x1=forecast_start,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="gray", width=2, dash="dot")
    )
    fig.add_annotation(
        x=forecast_start,
        y=1,
        yref="paper",
        text="Forecast Start",
        showarrow=False,
        yshift=10
    )
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Revenue ($)",
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=30, b=0),
        height=400
    )
    
    st.plotly_chart(fig, key="forecast_chart")
    
    return forecast_df

def render_top_products(data, filters):
    """Render the top products chart."""
    st.markdown('<p class="section-header">🏆 Top 10 Products by Revenue</p>', unsafe_allow_html=True)
    
    products = data['product_summary'].head(10).copy()
    products = products.sort_values('TotalRevenue', ascending=True)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=products['TotalRevenue'],
        y=products['Description'].str[:40],
        orientation='h',
        marker=dict(
            color=products['TotalRevenue'],
            colorscale='Blues',
            showscale=False
        ),
        text=[format_currency(v) for v in products['TotalRevenue']],
        textposition='outside'
    ))
    
    fig.update_layout(
        xaxis_title="Revenue ($)",
        yaxis_title="",
        margin=dict(l=0, r=0, t=10, b=0),
        height=400
    )
    
    st.plotly_chart(fig, key="products_chart")

def render_category_chart(data, filters):
    """Render the sales by category pie chart."""
    st.markdown('<p class="section-header">📊 Revenue by Category</p>', unsafe_allow_html=True)
    
    transactions = data['transactions']
    
    # Apply filters
    df = transactions.copy()
    if len(filters['date_range']) == 2:
        start_date, end_date = filters['date_range']
        df = df[(df['Date'].dt.date >= start_date) & (df['Date'].dt.date <= end_date)]
    
    category_revenue = df[df['Revenue'] > 0].groupby('ProductCategory')['Revenue'].sum().reset_index()
    category_revenue = category_revenue.sort_values('Revenue', ascending=False)
    
    fig = px.pie(
        category_revenue,
        values='Revenue',
        names='ProductCategory',
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        height=400,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2)
    )
    
    st.plotly_chart(fig, key="category_chart")

def render_segment_chart(data, filters):
    """Render the customer segment chart."""
    st.markdown('<p class="section-header">👥 Revenue by Customer Segment</p>', unsafe_allow_html=True)
    
    customers = data['customer_summary'].copy()
    
    segment_revenue = customers.groupby('Segment')['TotalRevenue'].sum().reset_index()
    segment_revenue = segment_revenue.sort_values('TotalRevenue', ascending=False)
    
    # Define colors for segments
    colors = {'Platinum': '#9B59B6', 'Gold': '#F1C40F', 'Silver': '#95A5A6', 'Bronze': '#CD6155'}
    segment_revenue['Color'] = segment_revenue['Segment'].map(colors)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=segment_revenue['Segment'],
        y=segment_revenue['TotalRevenue'],
        marker_color=segment_revenue['Color'],
        text=[format_currency(v) for v in segment_revenue['TotalRevenue']],
        textposition='outside'
    ))
    
    fig.update_layout(
        xaxis_title="Customer Segment",
        yaxis_title="Total Revenue ($)",
        margin=dict(l=0, r=0, t=10, b=0),
        height=400
    )
    
    st.plotly_chart(fig, key="segment_chart")

def render_forecast_table(forecast_df, model_data):
    """Render the forecast details section."""
    st.markdown('<p class="section-header">📋 30-Day Forecast Details</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if forecast_df is not None:
            display_df = forecast_df.copy()
            display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
            display_df['Forecast'] = display_df['Forecast'].apply(lambda x: f"${x:,.2f}")
            display_df['Lower'] = display_df['Lower'].apply(lambda x: f"${x:,.2f}")
            display_df['Upper'] = display_df['Upper'].apply(lambda x: f"${x:,.2f}")
            
            st.dataframe(
                display_df.rename(columns={
                    'Date': 'Date',
                    'Forecast': 'Predicted Revenue',
                    'Lower': 'Lower Bound',
                    'Upper': 'Upper Bound'
                }),
                height=400
            )
    
    with col2:
        st.markdown("### Model Performance")
        
        if model_data is not None:
            metrics = model_data.get('metrics', {})
            
            st.metric("Model Type", model_data.get('model_name', 'Unknown'))
            st.metric("Validation R²", f"{metrics.get('validation_r2', 0):.4f}")
            st.metric("Validation MAE", f"${metrics.get('validation_mae', 0):,.2f}")
            st.metric("Test R²", f"{metrics.get('test_r2', 0):.4f}")
            st.metric("Test MAE", f"${metrics.get('test_mae', 0):,.2f}")
            
            trained_at = model_data.get('trained_at', 'Unknown')
            if trained_at != 'Unknown':
                st.caption(f"Model trained: {trained_at[:19]}")
        else:
            st.warning("Model metrics not available")

def render_footer():
    """Render the dashboard footer."""
    st.markdown("---")
    st.markdown(
        '<p class="footer">Sales Analytics Dashboard | Built with Streamlit & Plotly</p>',
        unsafe_allow_html=True
    )

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main application entry point."""
    # Load data
    try:
        data = load_data()
        model_data = load_forecast_model()
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.info("Please ensure the ETL pipeline has been run first: `python src/etl_pipeline.py`")
        return
    
    # Render sidebar and get filters
    filters = render_sidebar(data)
    
    # Render header
    render_header()
    
    # Render key metrics
    st.markdown("---")
    filtered_df = render_metrics(data, filters)
    
    st.markdown("---")
    
    # Main charts section
    # Row 1: Revenue Over Time
    render_revenue_chart(data, filters, filtered_df)
    
    st.markdown("---")
    
    # Row 2: Forecast
    forecast_df = render_forecast_chart(data, model_data)
    
    st.markdown("---")
    
    # Row 3: Two columns
    col1, col2 = st.columns(2)
    
    with col1:
        render_top_products(data, filters)
    
    with col2:
        render_category_chart(data, filters)
    
    st.markdown("---")
    
    # Row 4: Customer Segments
    col1, col2 = st.columns([1, 1])
    
    with col1:
        render_segment_chart(data, filters)
    
    with col2:
        # Additional stats
        st.markdown('<p class="section-header">📈 Quick Stats</p>', unsafe_allow_html=True)
        
        daily = data['daily_summary']
        
        stats_col1, stats_col2 = st.columns(2)
        
        with stats_col1:
            st.metric("Days of Data", len(daily))
            st.metric("Avg Daily Revenue", format_currency(daily['Revenue'].mean()))
            st.metric("Best Day Revenue", format_currency(daily['Revenue'].max()))
        
        with stats_col2:
            st.metric("Total Customers", format_number(len(data['customer_summary'])))
            st.metric("Total Products", format_number(len(data['product_summary'])))
            st.metric("Avg Daily Orders", format_number(daily['Orders'].mean()))
    
    st.markdown("---")
    
    # Forecast details section
    render_forecast_table(forecast_df, model_data)
    
    # Footer
    render_footer()

if __name__ == "__main__":
    main()
