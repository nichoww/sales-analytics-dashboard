"""
Complete Data Quality Report for Sales Analytics Dashboard
"""

import pandas as pd
from pathlib import Path

# Load the data
DATA_FILE = Path(r"c:\Users\Administrator\Desktop\Projects\Sales Analytics Dashboard\data\raw\sales_data.csv")
print("=" * 70)
print("📊 COMPLETE DATA QUALITY REPORT - E-COMMERCE DATASET")
print("=" * 70)

df = pd.read_csv(DATA_FILE, encoding='latin-1')

# Parse dates properly
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Calculate Revenue (Total Sales)
df['Revenue'] = df['Quantity'] * df['UnitPrice']

# ============================================================
# BASIC STATISTICS
# ============================================================
print("\n" + "─" * 70)
print("1️⃣  BASIC DATASET INFO")
print("─" * 70)
print(f"   📦 Total Rows:              {len(df):,}")
print(f"   📋 Total Columns:           {len(df.columns)}")
print(f"   💾 File Size:               {DATA_FILE.stat().st_size / (1024*1024):.2f} MB")

# ============================================================
# DATE RANGE
# ============================================================
print("\n" + "─" * 70)
print("2️⃣  DATE RANGE")
print("─" * 70)
print(f"   📅 Start Date:              {df['InvoiceDate'].min().strftime('%Y-%m-%d')}")
print(f"   📅 End Date:                {df['InvoiceDate'].max().strftime('%Y-%m-%d')}")
print(f"   ⏱️  Time Span:               {(df['InvoiceDate'].max() - df['InvoiceDate'].min()).days} days")
print(f"   📆 Unique Days:             {df['InvoiceDate'].dt.date.nunique()}")

# ============================================================
# PRODUCTS & CUSTOMERS
# ============================================================
print("\n" + "─" * 70)
print("3️⃣  PRODUCTS & CUSTOMERS")
print("─" * 70)
print(f"   🛒 Unique Products (StockCode): {df['StockCode'].nunique():,}")
print(f"   📝 Unique Descriptions:         {df['Description'].nunique():,}")
print(f"   👥 Unique Customers:            {df['CustomerID'].dropna().nunique():,}")
print(f"   🧾 Unique Invoices:             {df['InvoiceNo'].nunique():,}")
print(f"   🌍 Unique Countries:            {df['Country'].nunique():,}")

# Top countries
print("\n   🔝 Top 5 Countries by Transactions:")
top_countries = df['Country'].value_counts().head(5)
for country, count in top_countries.items():
    pct = count / len(df) * 100
    print(f"      • {country}: {count:,} ({pct:.1f}%)")

# ============================================================
# MISSING VALUES
# ============================================================
print("\n" + "─" * 70)
print("4️⃣  MISSING VALUES")
print("─" * 70)
missing = df.isnull().sum()
for col in df.columns:
    if missing[col] > 0:
        pct = missing[col] / len(df) * 100
        print(f"   ⚠️  {col}: {missing[col]:,} missing ({pct:.2f}%)")

if missing.sum() == 0:
    print("   ✅ No missing values!")
else:
    print(f"\n   📊 Total missing cells: {missing.sum():,}")

# ============================================================
# REVENUE & FINANCIAL METRICS
# ============================================================
print("\n" + "─" * 70)
print("5️⃣  REVENUE & FINANCIAL METRICS")
print("─" * 70)

# Filter valid transactions (positive quantity and price)
valid_df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

print(f"\n   💰 UNIT PRICE:")
print(f"      Min:     ${df['UnitPrice'].min():.2f}")
print(f"      Max:     ${df['UnitPrice'].max():,.2f}")
print(f"      Mean:    ${df['UnitPrice'].mean():.2f}")
print(f"      Median:  ${df['UnitPrice'].median():.2f}")

print(f"\n   📦 QUANTITY PER TRANSACTION:")
print(f"      Min:     {df['Quantity'].min():,}")
print(f"      Max:     {df['Quantity'].max():,}")
print(f"      Mean:    {df['Quantity'].mean():.2f}")
print(f"      Median:  {df['Quantity'].median():.0f}")

print(f"\n   💵 REVENUE (Quantity × UnitPrice):")
print(f"      Min:     ${valid_df['Revenue'].min():.2f}")
print(f"      Max:     ${valid_df['Revenue'].max():,.2f}")
print(f"      Mean:    ${valid_df['Revenue'].mean():.2f}")
print(f"      Total:   ${valid_df['Revenue'].sum():,.2f}")

# ============================================================
# DATA QUALITY ISSUES
# ============================================================
print("\n" + "─" * 70)
print("6️⃣  DATA QUALITY OBSERVATIONS")
print("─" * 70)

# Negative quantities (returns/cancellations)
neg_qty = df[df['Quantity'] < 0]
print(f"   🔄 Returns/Cancellations (negative qty): {len(neg_qty):,} rows ({len(neg_qty)/len(df)*100:.2f}%)")

# Zero or negative prices
zero_price = df[df['UnitPrice'] <= 0]
print(f"   ⚠️  Zero/Negative Prices: {len(zero_price):,} rows ({len(zero_price)/len(df)*100:.2f}%)")

# Invoice patterns
cancelled = df[df['InvoiceNo'].astype(str).str.startswith('C')]
print(f"   ❌ Cancelled Invoices (starts with 'C'): {len(cancelled):,} rows")

# ============================================================
# VERIFICATION CHECKLIST
# ============================================================
print("\n" + "─" * 70)
print("✅ VERIFICATION CHECKLIST")
print("─" * 70)

checks = {
    "Rows ≥ 50,000": len(df) >= 50000,
    "Has Dates (InvoiceDate)": 'InvoiceDate' in df.columns,
    "Has Products (StockCode/Description)": 'StockCode' in df.columns and 'Description' in df.columns,
    "Has Quantities": 'Quantity' in df.columns,
    "Has Prices (UnitPrice)": 'UnitPrice' in df.columns,
    "Has Customers (CustomerID)": 'CustomerID' in df.columns,
}

for check, passed in checks.items():
    status = "✅" if passed else "❌"
    print(f"   {status} {check}")

print("\n" + "=" * 70)
print("📁 DATA SAVED TO: data/raw/sales_data.csv")
print("=" * 70)

# ============================================================
# COLUMN MAPPING REFERENCE
# ============================================================
print("\n" + "─" * 70)
print("📋 COLUMN REFERENCE FOR DASHBOARD DEVELOPMENT")
print("─" * 70)
print("""
   Column Name     │ Description                    │ Type
   ────────────────┼────────────────────────────────┼─────────
   InvoiceNo       │ Invoice/Transaction ID         │ string
   StockCode       │ Product Code                   │ string
   Description     │ Product Name                   │ string
   Quantity        │ Quantity Purchased             │ int
   InvoiceDate     │ Transaction Date/Time          │ datetime
   UnitPrice       │ Price per Unit                 │ float
   CustomerID      │ Customer Identifier            │ float
   Country         │ Customer's Country             │ string
   Revenue*        │ Quantity × UnitPrice (derived) │ float

   * Revenue column added during analysis
""")
