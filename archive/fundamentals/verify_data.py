import pandas as pd
import os

# Define file paths
base_dir = r"c:\Users\Dell\Desktop\DA6701\ass2\fundamentals"
income_file = os.path.join(base_dir, "RELIANCE.BO_QUARTER_INCOME_STATEMENT_FROM_PERPLEXITY.csv")
balance_file = os.path.join(base_dir, "RELIANCE.BO_QUARTER_BALANCE_SHEET_FROM_PERPLEXITY.csv")
key_stats_file = os.path.join(base_dir, "RELIANCE.BO_QUARTER_KEY_STATS_FROM_PERPLEXITY.csv")

def load_and_clean(filepath):
    # Read CSV, transposing so dates are index
    df = pd.read_csv(filepath, index_col=0)
    # Clean currency symbols and commas
    # Transpose first to get dates as rows
    df = df.T
    # Strip any potential whitespace from column names
    df.columns = df.columns.str.strip()
    
    for col in df.columns:
        # metrics often come as objects due to formatting
        try:
            df[col] = df[col].astype(str).str.replace('₹', '').str.replace(',', '').str.replace('%', '')
            df[col] = pd.to_numeric(df[col], errors='coerce')
        except Exception:
             continue # skip if already numeric or other issue
    return df

try:
    print("Loading files...")
    income_df = load_and_clean(income_file)
    balance_df = load_and_clean(balance_file)
    key_stats_df = load_and_clean(key_stats_file)
    
    print("Files loaded. Checking required columns...")
    
    # Required Metrics Check
    missing = []
    
    # Income Statement
    if 'Revenue' not in income_df.columns: missing.append("Revenue")
    if 'Net Income' not in income_df.columns: missing.append("Net Income")
    if 'EPS' not in income_df.columns and 'EPS Diluted' not in income_df.columns: missing.append("EPS")
    if 'Weighted Avg Shares Out' not in income_df.columns: missing.append("Shares Outstanding")

    # Balance Sheet
    if 'Total Debt' not in balance_df.columns: missing.append("Total Debt")
    if 'Total Equity' not in balance_df.columns: missing.append("Total Equity")
    
    # Key Stats
    if 'Market Cap' not in key_stats_df.columns: missing.append("Market Cap (for Price)")

    if missing:
        print(f"MISSING COLUMNS: {missing}")
    else:
        print("All required base columns found.")
        
    # Derived Data Check
    print("\nChecking for non-empty data in required fields (first 5 rows):")
    
    # Check Price Derivation
    price = key_stats_df['Market Cap'] / income_df['Weighted Avg Shares Out']
    print(f"Derived Price (First 5): \n{price.head().to_string()}")
    
    print("Checks complete.")

except Exception as e:
    print(f"An error occurred: {e}")
