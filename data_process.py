import pandas as pd
from training_calender import trading_days
FEATURES = ["SPY_LOG_RET", "abs_delta", "delta_sq", "DTE", "VIX", "vov"]
TARGET = "IV_DELTA"

def preprocess_option_panel(raw):
    """Clean the options and add the features, target date and month."""
    # build the set with missing VIX
    C = raw[raw["VIX"].isna()]['QUOTE_DATE'].unique()

    # detect the missing trading days
    trading_dates = trading_days(start = raw['QUOTE_DATE'].min(), end = raw['QUOTE_DATE'].max())
    # add features
    df = raw.copy()
    df['DTE'] = df['DTE'].round()
    df["abs_delta"] = df["DELTA"].abs()
    df["delta_sq"] = df["DELTA"] ** 2 

    # The answer is known on the next trading date in the file
    dates = sorted(raw['QUOTE_DATE'].unique())
    next_day = dict(zip(dates[:-1],dates[1:]))
    next_trading_day = dict(zip(trading_dates[:-1], trading_dates[1:]))
    df["TARGET_DATE"] = df["QUOTE_DATE"].map(next_day)
    df = df[df['TARGET_DATE'] == df['QUOTE_DATE'
                                    ].map(next_trading_day)]
    df["YM"] = pd.to_datetime(df["TARGET_DATE"]).dt.to_period("M")

    #filter
    filtered = df[(df['DTE'] > 14) & (df['abs_delta'] >= 0.05) & (df['abs_delta'] <= 0.95) & (~df['QUOTE_DATE'].isin(C)) & (~df['TARGET_DATE'].isin(C))].copy()
    filtered = add_vol_of_vol(filtered, trading_dates)
    # Standardize continuous features using rolling training statistics
    return filtered.dropna(subset = FEATURES + [TARGET, "TARGET_DATE"])

def add_vol_of_vol(df, trading_dates, window=21, min_days=10):
    """Rolling std of the average daily IV change of at-the-money options."""
    atm = df[df["abs_delta"].between(0.4, 0.6)]
    daily_change = atm.groupby("TARGET_DATE")["IV_DELTA"].mean().reindex(trading_dates)
    vov = daily_change.rolling(window, min_periods=min_days).std()
    return df.assign(vov=df["QUOTE_DATE"].map(vov))

def chronological_split(df, train_months=36):
    # Implement rolling window splitting across chronological months
    months = sorted(df['YM'].unique())
    for i in range(train_months, len(months)):
        train_set = df[df['YM'].isin(months[i - train_months : i])]
        test_set = df[df['YM'] == months[i]]
        yield train_set, test_set

def z_score(train, test, features=FEATURES):
    """Standardize both sets with the mean and std of the training set."""
    mean = train[features].mean()
    std = train[features].std()
    return (train[features] - mean) / std, (test[features] - mean) / std