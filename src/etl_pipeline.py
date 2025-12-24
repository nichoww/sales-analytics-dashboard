"""
Sales Analytics Dashboard - ETL Pipeline
=========================================
Extract, Transform, Load pipeline for sales data processing.

Usage: python src/etl_pipeline.py
"""

import pandas as pd
import numpy as np
import sqlite3
import logging
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths
PROJECT_DIR = Path(__file__).parent.parent
RAW_DATA_PATH = PROJECT_DIR / "data" / "raw" / "sales_data.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DATABASE_PATH = PROCESSED_DIR / "sales.db"
LOG_DIR = PROJECT_DIR / "logs"

# Required columns in source data
REQUIRED_COLUMNS = [
    'InvoiceNo', 'StockCode', 'Description', 'Quantity',
    'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country'
]

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging():
    """Configure logging to file and console."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"etl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    # Fix for Windows console encoding
    for handler in logging.root.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.stream = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)
    return logging.getLogger(__name__)

# ============================================================================
# EXTRACT PHASE
# ============================================================================

def extract(logger) -> pd.DataFrame:
    """
    Extract data from raw CSV file.
    
    Returns:
        pd.DataFrame: Raw data loaded from CSV
    """
    logger.info("=" * 60)
    logger.info("EXTRACT PHASE")
    logger.info("=" * 60)
    
    # Check if file exists
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw data file not found: {RAW_DATA_PATH}")
    
    logger.info(f"Reading data from: {RAW_DATA_PATH}")
    
    # Read CSV with progress
    df = pd.read_csv(RAW_DATA_PATH, encoding='latin-1')
    logger.info(f"Loaded {len(df):,} rows and {len(df.columns)} columns")
    
    # Validate required columns
    logger.info("Validating required columns...")
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    logger.info("✓ All required columns present")
    
    # Validate data types
    logger.info("Validating data types...")
    type_issues = []
    
    # Check numeric columns
    if not pd.api.types.is_numeric_dtype(df['Quantity']):
        type_issues.append("Quantity should be numeric")
    if not pd.api.types.is_numeric_dtype(df['UnitPrice']):
        type_issues.append("UnitPrice should be numeric")
    
    if type_issues:
        for issue in type_issues:
            logger.warning(f"  ⚠ {issue}")
    else:
        logger.info("✓ Data types validated")
    
    # Log extraction summary
    logger.info(f"Extract complete: {len(df):,} records extracted")
    
    return df

# ============================================================================
# TRANSFORM PHASE
# ============================================================================

def transform(df: pd.DataFrame, logger) -> dict:
    """
    Transform raw data: clean, derive fields, aggregate.
    
    Args:
        df: Raw DataFrame from extract phase
        
    Returns:
        dict: Dictionary of transformed DataFrames
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("TRANSFORM PHASE")
    logger.info("=" * 60)
    
    # Create a copy to avoid modifying original
    df = df.copy()
    initial_rows = len(df)
    
    # -------------------------------------------------------------------------
    # Step 1: Clean Missing Values
    # -------------------------------------------------------------------------
    logger.info("Step 1: Cleaning missing values...")
    
    with tqdm(total=4, desc="  Cleaning", leave=False) as pbar:
        # Fill missing descriptions
        df['Description'] = df['Description'].fillna('UNKNOWN PRODUCT')
        pbar.update(1)
        
        # Fill missing CustomerID with placeholder
        df['CustomerID'] = df['CustomerID'].fillna(-1).astype(int)
        pbar.update(1)
        
        # Remove rows with invalid quantities (0)
        df = df[df['Quantity'] != 0]
        pbar.update(1)
        
        # Remove rows with invalid prices (negative or 0 for non-returns)
        df = df[~((df['UnitPrice'] <= 0) & (df['Quantity'] > 0))]
        pbar.update(1)
    
    logger.info(f"  Rows after cleaning: {len(df):,} (removed {initial_rows - len(df):,})")
    
    # -------------------------------------------------------------------------
    # Step 2: Parse Dates and Derive Time Fields
    # -------------------------------------------------------------------------
    logger.info("Step 2: Deriving date/time fields...")
    
    with tqdm(total=6, desc="  Date fields", leave=False) as pbar:
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        pbar.update(1)
        
        df['Date'] = df['InvoiceDate'].dt.date
        pbar.update(1)
        
        df['Year'] = df['InvoiceDate'].dt.year
        pbar.update(1)
        
        df['Month'] = df['InvoiceDate'].dt.month
        pbar.update(1)
        
        df['Quarter'] = df['InvoiceDate'].dt.quarter
        pbar.update(1)
        
        df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
        df['WeekOfYear'] = df['InvoiceDate'].dt.isocalendar().week.astype(int)
        df['YearMonth'] = df['InvoiceDate'].dt.to_period('M').astype(str)
        df['YearWeek'] = df['Year'].astype(str) + '-W' + df['WeekOfYear'].astype(str).str.zfill(2)
        pbar.update(1)
    
    logger.info("  ✓ Added: Year, Month, Quarter, DayOfWeek, WeekOfYear, YearMonth, YearWeek")
    
    # -------------------------------------------------------------------------
    # Step 3: Calculate Revenue
    # -------------------------------------------------------------------------
    logger.info("Step 3: Calculating revenue...")
    
    df['Revenue'] = df['Quantity'] * df['UnitPrice']
    df['Revenue'] = df['Revenue'].round(2)
    
    # Flag returns (negative quantities)
    df['IsReturn'] = df['Quantity'] < 0
    
    logger.info(f"  Total Revenue: ${df[df['Revenue'] > 0]['Revenue'].sum():,.2f}")
    logger.info(f"  Returns Value: ${abs(df[df['Revenue'] < 0]['Revenue'].sum()):,.2f}")
    
    # -------------------------------------------------------------------------
    # Step 4: Customer Segmentation
    # -------------------------------------------------------------------------
    logger.info("Step 4: Creating customer segments...")
    
    with tqdm(total=2, desc="  Segmenting", leave=False) as pbar:
        # Calculate customer metrics for segmentation
        customer_stats = df[df['CustomerID'] != -1].groupby('CustomerID').agg({
            'Revenue': 'sum',
            'InvoiceNo': 'nunique',
            'Quantity': 'sum'
        }).reset_index()
        customer_stats.columns = ['CustomerID', 'TotalRevenue', 'OrderCount', 'TotalQuantity']
        pbar.update(1)
        
        # Create segments based on revenue quartiles
        customer_stats['CustomerSegment'] = pd.qcut(
            customer_stats['TotalRevenue'], 
            q=4, 
            labels=['Bronze', 'Silver', 'Gold', 'Platinum']
        )
        pbar.update(1)
    
    # Merge back to main dataframe
    df = df.merge(
        customer_stats[['CustomerID', 'CustomerSegment']], 
        on='CustomerID', 
        how='left'
    )
    # Convert categorical to string to allow fillna with 'Guest'
    df['CustomerSegment'] = df['CustomerSegment'].astype(str).replace('nan', 'Guest')
    
    segment_counts = df['CustomerSegment'].value_counts()
    logger.info(f"  Segments: {dict(segment_counts)}")
    
    # -------------------------------------------------------------------------
    # Step 5: Product Categories
    # -------------------------------------------------------------------------
    logger.info("Step 5: Categorizing products...")
    
    def categorize_product(description):
        """Categorize product based on description keywords."""
        if pd.isna(description):
            return 'Other'
        desc = str(description).upper()
        
        if any(w in desc for w in ['BAG', 'SHOPPER', 'CARRIER']):
            return 'Bags'
        elif any(w in desc for w in ['LIGHT', 'CANDLE', 'LAMP', 'LANTERN']):
            return 'Lighting'
        elif any(w in desc for w in ['CUP', 'MUG', 'GLASS', 'BOTTLE', 'JAR']):
            return 'Drinkware'
        elif any(w in desc for w in ['FRAME', 'PICTURE', 'PHOTO']):
            return 'Frames'
        elif any(w in desc for w in ['BOX', 'STORAGE', 'TIN', 'CONTAINER']):
            return 'Storage'
        elif any(w in desc for w in ['CLOCK', 'WATCH', 'TIME']):
            return 'Clocks'
        elif any(w in desc for w in ['CHRISTMAS', 'XMAS', 'TREE']):
            return 'Christmas'
        elif any(w in desc for w in ['HEART', 'LOVE', 'WEDDING']):
            return 'Gifts'
        elif any(w in desc for w in ['GARDEN', 'PLANT', 'FLOWER']):
            return 'Garden'
        elif any(w in desc for w in ['KITCHEN', 'COOK', 'FOOD']):
            return 'Kitchen'
        else:
            return 'Other'
    
    with tqdm(total=1, desc="  Categorizing", leave=False) as pbar:
        df['ProductCategory'] = df['Description'].apply(categorize_product)
        pbar.update(1)
    
    category_counts = df['ProductCategory'].value_counts()
    logger.info(f"  Categories: {len(category_counts)} unique categories")
    
    # Store transactions DataFrame
    transactions = df.copy()
    
    # -------------------------------------------------------------------------
    # Step 6: Create Daily Summary with Moving Averages
    # -------------------------------------------------------------------------
    logger.info("Step 6: Creating daily summary with moving averages...")
    
    with tqdm(total=2, desc="  Daily agg", leave=False) as pbar:
        daily_summary = df[~df['IsReturn']].groupby('Date').agg({
            'Revenue': 'sum',
            'Quantity': 'sum',
            'InvoiceNo': 'nunique',
            'CustomerID': 'nunique',
            'StockCode': 'nunique'
        }).reset_index()
        daily_summary.columns = ['Date', 'Revenue', 'Quantity', 'Orders', 'Customers', 'Products']
        daily_summary = daily_summary.sort_values('Date')
        pbar.update(1)
        
        # Calculate moving averages
        daily_summary['Revenue_MA7'] = daily_summary['Revenue'].rolling(window=7, min_periods=1).mean().round(2)
        daily_summary['Revenue_MA30'] = daily_summary['Revenue'].rolling(window=30, min_periods=1).mean().round(2)
        daily_summary['Orders_MA7'] = daily_summary['Orders'].rolling(window=7, min_periods=1).mean().round(2)
        daily_summary['Orders_MA30'] = daily_summary['Orders'].rolling(window=30, min_periods=1).mean().round(2)
        pbar.update(1)
    
    logger.info(f"  Daily records: {len(daily_summary):,} days")
    
    # -------------------------------------------------------------------------
    # Step 7: Create Weekly Summary
    # -------------------------------------------------------------------------
    logger.info("Step 7: Creating weekly summary...")
    
    weekly_summary = df[~df['IsReturn']].groupby('YearWeek').agg({
        'Revenue': 'sum',
        'Quantity': 'sum',
        'InvoiceNo': 'nunique',
        'CustomerID': 'nunique',
        'StockCode': 'nunique'
    }).reset_index()
    weekly_summary.columns = ['YearWeek', 'Revenue', 'Quantity', 'Orders', 'Customers', 'Products']
    
    logger.info(f"  Weekly records: {len(weekly_summary):,} weeks")
    
    # -------------------------------------------------------------------------
    # Step 8: Create Monthly Summary
    # -------------------------------------------------------------------------
    logger.info("Step 8: Creating monthly summary...")
    
    monthly_summary = df[~df['IsReturn']].groupby('YearMonth').agg({
        'Revenue': 'sum',
        'Quantity': 'sum',
        'InvoiceNo': 'nunique',
        'CustomerID': 'nunique',
        'StockCode': 'nunique'
    }).reset_index()
    monthly_summary.columns = ['YearMonth', 'Revenue', 'Quantity', 'Orders', 'Customers', 'Products']
    
    # Add growth metrics
    monthly_summary['Revenue_Growth'] = monthly_summary['Revenue'].pct_change() * 100
    monthly_summary['Revenue_Growth'] = monthly_summary['Revenue_Growth'].round(2)
    
    logger.info(f"  Monthly records: {len(monthly_summary):,} months")
    
    # -------------------------------------------------------------------------
    # Step 9: Create Customer Summary
    # -------------------------------------------------------------------------
    logger.info("Step 9: Creating customer summary...")
    
    customer_summary = df[df['CustomerID'] != -1].groupby('CustomerID').agg({
        'Revenue': 'sum',
        'Quantity': 'sum',
        'InvoiceNo': 'nunique',
        'StockCode': 'nunique',
        'InvoiceDate': ['min', 'max'],
        'Country': 'first',
        'CustomerSegment': 'first'
    })
    customer_summary.columns = [
        'TotalRevenue', 'TotalQuantity', 'OrderCount', 'UniqueProducts',
        'FirstPurchase', 'LastPurchase', 'Country', 'Segment'
    ]
    customer_summary = customer_summary.reset_index()
    customer_summary['AvgOrderValue'] = (customer_summary['TotalRevenue'] / customer_summary['OrderCount']).round(2)
    
    logger.info(f"  Customer records: {len(customer_summary):,} customers")
    
    # -------------------------------------------------------------------------
    # Step 10: Create Product Summary
    # -------------------------------------------------------------------------
    logger.info("Step 10: Creating product summary...")
    
    product_summary = df[~df['IsReturn']].groupby(['StockCode', 'Description']).agg({
        'Revenue': 'sum',
        'Quantity': 'sum',
        'InvoiceNo': 'nunique',
        'CustomerID': 'nunique',
        'UnitPrice': 'mean',
        'ProductCategory': 'first'
    }).reset_index()
    product_summary.columns = [
        'StockCode', 'Description', 'TotalRevenue', 'TotalQuantity', 
        'OrderCount', 'UniqueCustomers', 'AvgPrice', 'Category'
    ]
    product_summary['AvgPrice'] = product_summary['AvgPrice'].round(2)
    
    logger.info(f"  Product records: {len(product_summary):,} products")
    
    # -------------------------------------------------------------------------
    # Transform Complete
    # -------------------------------------------------------------------------
    logger.info("")
    logger.info("Transform complete!")
    
    return {
        'transactions': transactions,
        'daily_summary': daily_summary,
        'weekly_summary': weekly_summary,
        'monthly_summary': monthly_summary,
        'customer_summary': customer_summary,
        'product_summary': product_summary
    }

# ============================================================================
# LOAD PHASE
# ============================================================================

def load(data: dict, logger):
    """
    Load transformed data into SQLite database.
    
    Args:
        data: Dictionary of DataFrames to load
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("LOAD PHASE")
    logger.info("=" * 60)
    
    # Create processed directory
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Remove existing database if exists
    if DATABASE_PATH.exists():
        DATABASE_PATH.unlink()
        logger.info(f"Removed existing database")
    
    logger.info(f"Creating database: {DATABASE_PATH}")
    
    # Connect to SQLite
    conn = sqlite3.connect(DATABASE_PATH)
    
    try:
        tables = list(data.keys())
        
        with tqdm(total=len(tables), desc="  Loading tables") as pbar:
            for table_name, df in data.items():
                # Convert date columns to string for SQLite compatibility
                df_copy = df.copy()
                for col in df_copy.columns:
                    if df_copy[col].dtype == 'datetime64[ns]':
                        df_copy[col] = df_copy[col].astype(str)
                    elif str(df_copy[col].dtype) == 'object':
                        # Check if it's a date object
                        if hasattr(df_copy[col].iloc[0] if len(df_copy) > 0 else None, 'strftime'):
                            df_copy[col] = df_copy[col].astype(str)
                
                # Load to database
                df_copy.to_sql(table_name, conn, index=False, if_exists='replace')
                logger.info(f"  ✓ Loaded {table_name}: {len(df):,} rows")
                pbar.update(1)
        
        # Create indexes for better query performance
        logger.info("Creating indexes...")
        cursor = conn.cursor()
        
        indexes = [
            "CREATE INDEX idx_transactions_date ON transactions(Date)",
            "CREATE INDEX idx_transactions_customer ON transactions(CustomerID)",
            "CREATE INDEX idx_transactions_product ON transactions(StockCode)",
            "CREATE INDEX idx_daily_date ON daily_summary(Date)",
            "CREATE INDEX idx_monthly_yearmonth ON monthly_summary(YearMonth)",
            "CREATE INDEX idx_customer_id ON customer_summary(CustomerID)",
            "CREATE INDEX idx_product_code ON product_summary(StockCode)"
        ]
        
        for idx_sql in indexes:
            try:
                cursor.execute(idx_sql)
            except sqlite3.OperationalError:
                pass  # Index might already exist
        
        conn.commit()
        logger.info("  ✓ Indexes created")
        
    finally:
        conn.close()
    
    logger.info(f"Database saved: {DATABASE_PATH}")
    logger.info(f"Database size: {DATABASE_PATH.stat().st_size / (1024*1024):.2f} MB")

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================

def print_summary(data: dict, logger):
    """Print summary statistics of the ETL process."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("ETL SUMMARY")
    logger.info("=" * 60)
    
    transactions = data['transactions']
    daily = data['daily_summary']
    monthly = data['monthly_summary']
    customers = data['customer_summary']
    products = data['product_summary']
    
    print("\n" + "─" * 60)
    print("📊 DATASET OVERVIEW")
    print("─" * 60)
    print(f"  Total Transactions:     {len(transactions):,}")
    print(f"  Date Range:             {daily['Date'].min()} to {daily['Date'].max()}")
    print(f"  Total Days:             {len(daily):,}")
    print(f"  Total Months:           {len(monthly):,}")
    
    print("\n" + "─" * 60)
    print("💰 REVENUE METRICS")
    print("─" * 60)
    total_rev = transactions[transactions['Revenue'] > 0]['Revenue'].sum()
    returns = abs(transactions[transactions['Revenue'] < 0]['Revenue'].sum())
    net_rev = total_rev - returns
    print(f"  Gross Revenue:          ${total_rev:,.2f}")
    print(f"  Returns:                ${returns:,.2f}")
    print(f"  Net Revenue:            ${net_rev:,.2f}")
    print(f"  Avg Daily Revenue:      ${daily['Revenue'].mean():,.2f}")
    print(f"  Avg Monthly Revenue:    ${monthly['Revenue'].mean():,.2f}")
    
    print("\n" + "─" * 60)
    print("👥 CUSTOMER METRICS")
    print("─" * 60)
    print(f"  Total Customers:        {len(customers):,}")
    print(f"  Avg Orders/Customer:    {customers['OrderCount'].mean():.2f}")
    print(f"  Avg Revenue/Customer:   ${customers['TotalRevenue'].mean():,.2f}")
    print(f"  Customer Segments:")
    for seg in ['Platinum', 'Gold', 'Silver', 'Bronze']:
        count = len(customers[customers['Segment'] == seg])
        print(f"    • {seg}: {count:,}")
    
    print("\n" + "─" * 60)
    print("🛒 PRODUCT METRICS")
    print("─" * 60)
    print(f"  Total Products:         {len(products):,}")
    print(f"  Top Categories:")
    cat_rev = transactions.groupby('ProductCategory')['Revenue'].sum().sort_values(ascending=False)
    for cat, rev in cat_rev.head(5).items():
        print(f"    • {cat}: ${rev:,.2f}")
    
    print("\n" + "─" * 60)
    print("📁 DATABASE TABLES")
    print("─" * 60)
    for table_name, df in data.items():
        print(f"  • {table_name}: {len(df):,} rows, {len(df.columns)} columns")
    
    print("\n" + "═" * 60)
    print("✅ ETL PIPELINE COMPLETED SUCCESSFULLY")
    print("═" * 60)
    print(f"  Database: {DATABASE_PATH}")
    print(f"  Log files: {LOG_DIR}")
    print("")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Run the complete ETL pipeline."""
    start_time = datetime.now()
    
    # Setup logging
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("SALES ANALYTICS ETL PIPELINE")
    logger.info(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    try:
        # Extract
        raw_data = extract(logger)
        
        # Transform
        transformed_data = transform(raw_data, logger)
        
        # Load
        load(transformed_data, logger)
        
        # Summary
        print_summary(transformed_data, logger)
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        logger.info(f"Total execution time: {duration:.2f} seconds")
        
    except Exception as e:
        logger.error(f"ETL Pipeline failed: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
