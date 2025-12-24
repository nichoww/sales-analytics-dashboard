"""Verify SQLite database tables and data."""
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path(r"c:\Users\Administrator\Desktop\Projects\Sales Analytics Dashboard\data\processed\sales.db")

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("=" * 60)
print("DATABASE VERIFICATION")
print("=" * 60)

# Get all tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = [t[0] for t in cursor.fetchall()]

print(f"\nDatabase: {DB_PATH}")
print(f"Size: {DB_PATH.stat().st_size / (1024*1024):.2f} MB")
print(f"\nTables found: {len(tables)}")
print("-" * 60)

for table in tables:
    count = pd.read_sql(f"SELECT COUNT(*) as cnt FROM {table}", conn).iloc[0, 0]
    cols = pd.read_sql(f"SELECT * FROM {table} LIMIT 1", conn).columns.tolist()
    print(f"\n📋 {table}")
    print(f"   Rows: {count:,}")
    print(f"   Columns: {len(cols)} - {', '.join(cols[:5])}{'...' if len(cols) > 5 else ''}")

# Sample data
print("\n" + "=" * 60)
print("SAMPLE DATA")
print("=" * 60)

print("\n--- transactions (first 3 rows) ---")
df = pd.read_sql("SELECT InvoiceNo, StockCode, Description, Quantity, UnitPrice, Revenue, CustomerSegment, ProductCategory FROM transactions LIMIT 3", conn)
print(df.to_string())

print("\n--- daily_summary (first 5 rows) ---")
df = pd.read_sql("SELECT * FROM daily_summary LIMIT 5", conn)
print(df.to_string())

print("\n--- monthly_summary ---")
df = pd.read_sql("SELECT * FROM monthly_summary", conn)
print(df.to_string())

print("\n--- customer_summary (top 5 by revenue) ---")
df = pd.read_sql("SELECT CustomerID, TotalRevenue, OrderCount, Segment, Country FROM customer_summary ORDER BY TotalRevenue DESC LIMIT 5", conn)
print(df.to_string())

print("\n--- product_summary (top 5 by revenue) ---")
df = pd.read_sql("SELECT StockCode, Description, TotalRevenue, TotalQuantity, Category FROM product_summary ORDER BY TotalRevenue DESC LIMIT 5", conn)
print(df.to_string())

conn.close()
print("\n✅ Database verification complete!")
