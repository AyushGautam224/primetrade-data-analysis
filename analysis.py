import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the Data
df_sentiment = pd.read_csv('fear_greed_index.csv') 
df_trades = pd.read_csv('hyperliquid_trades.csv')

# 2. Data Cleaning & Date Formatting
df_sentiment['date'] = pd.to_datetime(df_sentiment['date']).dt.date

# Convert Hyperliquid Timestamp to readable dates 
df_trades['time_converted'] = pd.to_datetime(df_trades['Timestamp'], unit='ms')
df_trades['date'] = df_trades['time_converted'].dt.date

# Clean numeric columns to ensure math works
numeric_cols = ['Execution Price', 'Size Tokens', 'Size USD', 'Closed PnL']
for col in numeric_cols:
    if col in df_trades.columns:
        # Remove any commas or symbols if they exist, then convert to numeric
        df_trades[col] = pd.to_numeric(df_trades[col].astype(str).str.replace(',', ''), errors='coerce')

# 3. Merge Datasets
df = pd.merge(df_trades, df_sentiment, on='date', how='left')
df['is_win'] = df['Closed PnL'] > 0

# 4. Exploratory Data Analysis (EDA)
print("--- Overall Sentiment Distribution in Trades ---")
print(df['classification'].value_counts(normalize=True) * 100)

print("\n--- Trader Performance by Market Sentiment ---")
performance = df.groupby('classification').agg(
    Total_Trades=('Closed PnL', 'count'),
    Win_Rate=('is_win', 'mean'),
    Total_PnL=('Closed PnL', 'sum'),
    Average_PnL_Per_Trade=('Closed PnL', 'mean')
).reset_index()

performance['Win_Rate'] = (performance['Win_Rate'] * 100).round(2).astype(str) + '%'
print(performance.to_string(index=False))

print("\n--- Long vs. Short Success Rates in Sentiments ---")
side_performance = df.groupby(['classification', 'Side']).agg(
    Total_Trades=('Closed PnL', 'count'),
    Win_Rate=('is_win', 'mean'),
    Total_PnL=('Closed PnL', 'sum')
).reset_index()
side_performance['Win_Rate'] = (side_performance['Win_Rate'] * 100).round(2).astype(str) + '%'
print(side_performance.to_string(index=False))

# 5. Visualizations
plt.figure(figsize=(12, 5))

# Plot 1: Total PnL by Sentiment
plt.subplot(1, 2, 1)
sns.barplot(data=df, x='classification', y='Closed PnL', estimator=sum, errorbar=None)
plt.title('Total PnL by Market Sentiment')
plt.ylabel('Total PnL ($)')
plt.xticks(rotation=45)

# Plot 2: Trade Volume by Sentiment (since Leverage is missing)
plt.subplot(1, 2, 2)
sns.countplot(data=df, x='classification')
plt.title('Trade Volume by Sentiment')
plt.ylabel('Number of Trades')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()