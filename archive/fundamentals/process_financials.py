import pandas as pd
import os
import glob

# Configuration
BASE_DIR = r"c:\Users\Dell\Desktop\DA6701\ass2\fundamentals\data"
QUARTERLY_DIR = os.path.join(BASE_DIR, "quarterly_metrics")
DAILY_DIR = os.path.join(BASE_DIR, "daily_merged")
OUTPUT_SUFFIX = "_DERIVED_METRICS.csv"
DAILY_SUFFIX = "_DAILY.csv"

def clean_currency(series):
    """Cleans currency strings to floats."""
    return pd.to_numeric(series.astype(str).str.replace('₹', '').str.replace('$', '').str.replace(',', '').str.replace('%', ''), errors='coerce')

def get_files_for_ticker(ticker):
    """Finds the three required files for a ticker."""
    # Pattern is {TICKER}_QUARTER_{TYPE}_FROM_PERPLEXITY.csv
    # Ticker includes suffixes like .NS, .BO if present in filename
    return {
        'income': os.path.join(BASE_DIR, f"{ticker}_QUARTER_INCOME_STATEMENT_FROM_PERPLEXITY.csv"),
        'balance': os.path.join(BASE_DIR, f"{ticker}_QUARTER_BALANCE_SHEET_FROM_PERPLEXITY.csv"),
        'stats': os.path.join(BASE_DIR, f"{ticker}_QUARTER_KEY_STATS_FROM_PERPLEXITY.csv")
    }

def load_and_clean_df(filepath):
    """Loads CSV, transposes (dates as index), and cleans numeric columns."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath, index_col=0)
    df = df.T # Dates become rows
    
    # Clean column names
    df.columns = df.columns.str.strip()
    
    # Handle duplicate columns by keeping the first occurrence
    df = df.loc[:, ~df.columns.duplicated()]

    # Convert all columns to numeric
    for col in df.columns:
         try:
            df[col] = clean_currency(df[col])
         except Exception as e:
            print(f"Error cleaning column '{col}': {e}")
    
    # Convert index to datetime for sorting
    df.index = pd.to_datetime(df.index, errors='coerce')
    df = df.sort_index() # Ensure chronological order
    return df

def process_ticker(ticker):
    print(f"Processing {ticker}...")
    files = get_files_for_ticker(ticker)
    
    # Load DataFrames
    income_df = load_and_clean_df(files['income'])
    balance_df = load_and_clean_df(files['balance'])
    stats_df = load_and_clean_df(files['stats'])
    
    if income_df is None or balance_df is None or stats_df is None:
        print(f"Skipping {ticker} due to missing files.")
        return

    # --- 1. Extract Base Metrics ---
    # Merge all into one DF based on Date index
    # We use 'Revenue' as the base to align proper quarters
    
    # Select specific columns to avoid duplicates/confusion
    inc_cols = ['Revenue', 'Net Income', 'EPS', 'EPS Diluted', 'Weighted Avg Shares Out']
    bal_cols = ['Total Debt', 'Shareholder Equity', 'Total Equity']
    
    # Ensure columns exist before selecting
    inc_cols = [c for c in inc_cols if c in income_df.columns]
    
    # Start with Income Statement
    merged = income_df[inc_cols].copy()
    
    # Join Balance Sheet (Total Debt, Equity)
    equity_col = 'Total Equity' if 'Total Equity' in balance_df.columns else 'Shareholder Equity'
    
    bs_cols = []
    if 'Total Debt' in balance_df.columns: bs_cols.append('Total Debt')
    if equity_col in balance_df.columns: bs_cols.append(equity_col)
        
    merged = merged.join(balance_df[bs_cols], how='left')
    
    if equity_col in merged.columns:
        merged.rename(columns={equity_col: 'Shareholder_Equity'}, inplace=True)

    # Join Key Stats (Market Cap for Price)
    if 'Market Cap' in stats_df.columns:
        merged = merged.join(stats_df[['Market Cap']], how='left')

    # --- 2. Calculate Derived Ratios ---
    
    # Profit Margin = Net_Income / Revenue
    if 'Net Income' in merged.columns and 'Revenue' in merged.columns:
        merged['Profit_Margin'] = merged['Net Income'] / merged['Revenue']
        merged['Revenue_Growth_QoQ'] = merged['Revenue'].pct_change()
        merged['Profit_Growth_QoQ'] = merged['Net Income'].pct_change()
        merged['Revenue_Growth_YoY'] = merged['Revenue'].pct_change(periods=4)
        merged['Profit_Growth_YoY'] = merged['Net Income'].pct_change(periods=4)
        
        merged['NetIncome_TTM'] = merged['Net Income'].rolling(window=4).sum()
    
    # Debt_Equity = Total_Debt / Shareholder_Equity
    if 'Total Debt' in merged.columns and 'Shareholder_Equity' in merged.columns:
        merged['Debt_Equity'] = merged['Total Debt'] / merged['Shareholder_Equity']
        merged['Avg_Equity_TTM'] = merged['Shareholder_Equity'].rolling(window=4).mean()
    
    # EPS_TTM = sum(last 4 quarters EPS)
    eps_col = 'EPS Diluted' if 'EPS Diluted' in merged.columns else 'EPS'
    if eps_col in merged.columns:
        merged['EPS_TTM'] = merged[eps_col].rolling(window=4).sum()
    
    # Derive Price
    if 'Market Cap' in merged.columns and 'Weighted Avg Shares Out' in merged.columns:
        merged['Derived_Price'] = merged['Market Cap'] / merged['Weighted Avg Shares Out']
    
    # PE_TTM = Price / EPS_TTM
    if 'Derived_Price' in merged.columns and 'EPS_TTM' in merged.columns:
        merged['PE_TTM'] = merged['Derived_Price'] / merged['EPS_TTM']
    
    # ROE_TTM = NetIncome_TTM / AvgEquity
    if 'NetIncome_TTM' in merged.columns and 'Avg_Equity_TTM' in merged.columns:
        merged['ROE_TTM'] = merged['NetIncome_TTM'] / merged['Avg_Equity_TTM']

    # --- 3. Save Quarterly Metrics ---
    # Select columns to export (if they exist)
    wanted_cols = [
        'Revenue', 'Net Income', 'EPS', 'Total Debt', 'Shareholder_Equity',
        'Profit_Margin', 'Revenue_Growth_QoQ', 'Profit_Growth_QoQ', 
        'Revenue_Growth_YoY', 'Profit_Growth_YoY',
        'Debt_Equity', 'EPS_TTM', 'Derived_Price', 'PE_TTM', 'ROE_TTM'
    ]
    output_cols = [c for c in wanted_cols if c in merged.columns]
    
    quarterly_df = merged[output_cols].copy()
    
    quarterly_path = os.path.join(QUARTERLY_DIR, f"{ticker}{OUTPUT_SUFFIX}")
    quarterly_df.to_csv(quarterly_path)
    print(f"Saved quarterly metrics to: {quarterly_path}")

    # --- 4. Create Daily Series (Merge AsOf) ---
    # Define Date Range: Jan 1, 2020 to Dec 31, 2025
    dates = pd.date_range(start='2020-01-01', end='2025-12-31', freq='D')
    daily_df = pd.DataFrame({'Date': dates})
    
    # Prepare quarterly_df for merge_asof
    # reset_index to make Date a column, ensure it's sorted
    quarterly_df = quarterly_df.sort_index()
    quarterly_df['Date'] = quarterly_df.index
    
    # Merge AsOf (Backward)
    # unique columns to avoid duplicates if Date is in output_cols
    cols_to_merge = [c for c in quarterly_df.columns if c != 'Date']
    
    merged_daily = pd.merge_asof(
        daily_df, 
        quarterly_df[['Date'] + cols_to_merge], 
        on='Date', 
        direction='backward'
    )
    
    # Set Date as index for daily output
    merged_daily.set_index('Date', inplace=True)
    
    daily_path = os.path.join(DAILY_DIR, f"{ticker}{DAILY_SUFFIX}")
    merged_daily.to_csv(daily_path)
    print(f"Saved daily merged data to: {daily_path}")

def main():
    # Ensure output directories exist
    if not os.path.exists(QUARTERLY_DIR):
        os.makedirs(QUARTERLY_DIR)
    if not os.path.exists(DAILY_DIR):
        os.makedirs(DAILY_DIR)
        
    # Identify tickers by looking for _INCOME_STATEMENT files
    # Pattern: {TICKER}_QUARTER_INCOME_STATEMENT...
    pattern = os.path.join(BASE_DIR, "*_QUARTER_INCOME_STATEMENT_FROM_PERPLEXITY.csv")
    files = glob.glob(pattern)
    
    tickers = []
    suffix = "_QUARTER_INCOME_STATEMENT_FROM_PERPLEXITY.csv"
    for f in files:
        basename = os.path.basename(f)
        if basename.endswith(suffix):
            ticker = basename.replace(suffix, "")
            if ticker not in tickers:
                tickers.append(ticker)
    
    if not tickers:
        print("No ticker files found.")
        return

    print(f"Found tickers: {tickers}")
    
    for ticker in tickers:
        try:
            process_ticker(ticker)
        except Exception as e:
            print(f"Failed to process {ticker}: {e}")

if __name__ == "__main__":
    main()
