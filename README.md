# Sales Analytics Dashboard

A full-stack analytics and forecasting solution for e-commerce sales data.

## Features
- **ETL Pipeline:** Cleans and loads 540K+ transactions into SQLite
- **Machine Learning:** Random Forest forecasting (77% validation R²)
- **Interactive Dashboard:** Streamlit + Plotly, with filters and KPIs
- **REST API:** Flask endpoints for programmatic predictions

## Tech Stack
- Python 3.10+
- pandas, numpy, scikit-learn
- Streamlit, Plotly
- Flask, SQLite

## Project Structure
```
├── data/                # Raw and processed data (not tracked in git)
├── models/              # Trained ML models (not tracked in git)
├── figures/             # Generated charts (not tracked in git)
├── logs/                # Log files (not tracked in git)
├── src/
│   ├── etl_pipeline.py      # ETL pipeline
│   ├── sales_forecast.py    # ML training & forecasting
│   ├── sales_dashboard.py   # Streamlit dashboard
│   └── sales_api.py         # Flask API
├── .gitignore
├── README.md
```

## Quickstart
1. **Clone the repo:**
   ```
   git clone https://github.com/your-username/sales-analytics-dashboard.git
   cd sales-analytics-dashboard
   ```
2. **Create & activate a virtual environment:**
   ```
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   ```
3. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
4. **Run the ETL pipeline:**
   ```
   python src/etl_pipeline.py
   ```
5. **Train the model:**
   ```
   python src/sales_forecast.py
   ```
6. **Launch the dashboard:**
   ```
   streamlit run src/sales_dashboard.py
   ```
7. **Start the API:**
   ```
   python src/sales_api.py
   ```

## Notes
- Data, models, figures, and logs are excluded from git.
- For a demo, screenshots, and more, see the dashboard and API docs.

---

© 2025 Your Name. MIT License.
