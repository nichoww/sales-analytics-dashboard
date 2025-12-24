"""
Sales Analytics Dashboard - Data Download and Quality Report
Downloads the E-Commerce Dataset from Kaggle and performs initial analysis.
This dataset has ~541K transactions - perfect for analytics dashboards.
"""

import kagglehub
import pandas as pd
import shutil
import os
from pathlib import Path

# Set up paths
PROJECT_DIR = Path(r"c:\Users\Administrator\Desktop\Projects\Sales Analytics Dashboard")
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_FILE = RAW_DATA_DIR / "sales_data.csv"

print("=" * 60)
print("SALES ANALYTICS DASHBOARD - DATA SETUP")
print("=" * 60)

# Download the E-Commerce dataset from Kaggle (541K+ rows!)
print("\n📥 Downloading E-Commerce Dataset from Kaggle...")
print("   (This dataset has ~541K real transactions from UK retailer)")
path = kagglehub.dataset_download("carrie1/ecommerce-data")
print(f"   Dataset downloaded to: {path}")

# Find the CSV file
csv_files = list(Path(path).glob("*.csv"))
if csv_files:
    source_file = csv_files[0]
    print(f"   Found CSV file: {source_file.name}")
else:
    # Try xls files
    xls_files = list(Path(path).glob("*.xls*"))
    if xls_files:
        source_file = xls_files[0]
        print(f"   Found Excel file: {source_file.name}")
    else:
        print("   Looking for any data files...")
        all_files = list(Path(path).rglob("*"))
        print(f"   Files found: {[f.name for f in all_files]}")
        source_file = None

# Load the data
print("\n📊 Loading data into pandas...")
if source_file and source_file.suffix == '.csv':
    df = pd.read_csv(source_file, encoding='latin-1')
elif source_file and source_file.suffix in ['.xls', '.xlsx']:
    df = pd.read_excel(source_file)
else:
    # Try to load any CSV in subdirectories
    for f in Path(path).rglob("*.csv"):
        df = pd.read_csv(f, encoding='latin-1')
        source_file = f
        break

print(f"   ✅ Data loaded successfully!")

# Save to our raw data folder
print(f"\n💾 Saving data to: {OUTPUT_FILE}")
df.to_csv(OUTPUT_FILE, index=False)
print(f"   ✅ Data saved!")

# Display first few rows
print("\n" + "=" * 60)
print("FIRST 10 ROWS OF DATA")
print("=" * 60)
print(df.head(10).to_string())

# Display data types
print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)
print(df.dtypes.to_string())

# Data Quality Report
print("\n" + "=" * 60)
print("📋 DATA QUALITY REPORT")
print("=" * 60)

# Number of rows
print(f"\n1. NUMBER OF ROWS: {len(df):,}")
print(f"   NUMBER OF COLUMNS: {len(df.columns)}")

# Date range - find date columns
print(f"\n2. DATE RANGE:")
date_cols = [col for col in df.columns if 'date' in col.lower()]
for col in date_cols:
    try:
        df[col] = pd.to_datetime(df[col])
        print(f"   {col}: {df[col].min().strftime('%Y-%m-%d')} to {df[col].max().strftime('%Y-%m-%d')}")
    except:
        print(f"   {col}: Could not parse as date")

# Number of products/customers
print(f"\n3. UNIQUE COUNTS:")
# Look for product columns
product_cols = [col for col in df.columns if 'product' in col.lower()]
for col in product_cols:
    print(f"   Unique {col}: {df[col].nunique():,}")

# Look for customer columns
customer_cols = [col for col in df.columns if 'customer' in col.lower()]
for col in customer_cols:
    print(f"   Unique {col}: {df[col].nunique():,}")

# Category columns
if 'Category' in df.columns:
    print(f"   Unique Categories: {df['Category'].nunique()}")
if 'Sub-Category' in df.columns:
    print(f"   Unique Sub-Categories: {df['Sub-Category'].nunique()}")

# Missing values
print(f"\n4. MISSING VALUES:")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing': missing, 'Percentage': missing_pct})
missing_df = missing_df[missing_df['Missing'] > 0]
if len(missing_df) > 0:
    print(missing_df.to_string())
else:
    print("   ✅ No missing values found!")

# Revenue/Sales range
print(f"\n5. REVENUE/SALES RANGE:")
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
for col in numeric_cols:
    if any(keyword in col.lower() for keyword in ['sales', 'revenue', 'amount', 'profit', 'quantity', 'discount']):
        print(f"   {col}:")
        print(f"      Min: ${df[col].min():,.2f}" if 'quantity' not in col.lower() and 'discount' not in col.lower() else f"      Min: {df[col].min():,.2f}")
        print(f"      Max: ${df[col].max():,.2f}" if 'quantity' not in col.lower() and 'discount' not in col.lower() else f"      Max: {df[col].max():,.2f}")
        print(f"      Mean: ${df[col].mean():,.2f}" if 'quantity' not in col.lower() and 'discount' not in col.lower() else f"      Mean: {df[col].mean():,.2f}")
        print(f"      Total: ${df[col].sum():,.2f}" if 'quantity' not in col.lower() and 'discount' not in col.lower() else f"      Total: {df[col].sum():,.2f}")

# Verification checklist
print("\n" + "=" * 60)
print("✅ VERIFICATION CHECKLIST")
print("=" * 60)
print(f"   📦 Rows: {len(df):,} {'✅' if len(df) >= 10000 else '⚠️ Less than 10K rows'}")
print(f"   📅 Has Dates: {'✅' if len(date_cols) > 0 else '❌'}")
print(f"   🛒 Has Products: {'✅' if len(product_cols) > 0 else '❌'}")
print(f"   👥 Has Customers: {'✅' if len(customer_cols) > 0 else '❌'}")
print(f"   📊 Has Quantities: {'✅' if 'Quantity' in df.columns else '❌'}")
print(f"   💰 Has Sales/Prices: {'✅' if 'Sales' in df.columns else '❌'}")

# Column list
print("\n" + "=" * 60)
print("ALL COLUMNS")
print("=" * 60)
for i, col in enumerate(df.columns, 1):
    print(f"   {i}. {col}")

print("\n" + "=" * 60)
print(f"✅ DATA SAVED TO: {OUTPUT_FILE}")
print("=" * 60)
