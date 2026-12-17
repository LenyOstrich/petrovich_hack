import pandas as pd


def add_time_features(train: pd.DataFrame, test: pd.DataFrame,
                      date_col: str = "_date_taken",
                      window_days: int = 30):
    """
    Добавляет:
      - month (1..12), quarter, dayofweek, is_weekend
      - n_initiatives_window: сколько инициатив было за `window_days` до этой (включительно)
        Считается по train+test вместе, но это не статистика таргета — это счётчик событий
        (утечки нет: считаем только прошлые даты, не будущие)
    """
    train = train.copy()
    test = test.copy()

    for df in (train, test):
        d = pd.to_datetime(df[date_col], format="%d/%b/%y %H:%M", errors="coerce")
        df["month"] = d.dt.month
        df["quarter"] = d.dt.quarter
        df["dayofweek"] = d.dt.dayofweek
        df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)

    # n_initiatives_window: считаем по объединённому датасету,
    # но только «назад» (rolling на отсортированных датах)
    all_dates = pd.concat([
        train[date_col].rename("date"),
        test[date_col].rename("date"),
    ], ignore_index=True)
    all_sorted = all_dates.to_frame()
    all_sorted["date"] = pd.to_datetime(all_sorted["date"], format="%d/%b/%y %H:%M", errors="coerce")
    all_sorted = all_sorted.dropna().sort_values("date").reset_index(drop=True)

    all_sorted["n_initiatives_window"] = all_sorted["date"].apply(
        lambda d: ((all_sorted["date"] >= d - pd.Timedelta(days=window_days)) & (all_sorted["date"] <= d)).sum()
    ).astype(int)

    date_to_count = all_sorted.groupby("date")["n_initiatives_window"].last().to_dict()

    for df in (train, test):
        d = pd.to_datetime(df[date_col], format="%d/%b/%y %H:%M", errors="coerce")
        df["n_initiatives_window"] = d.map(date_to_count).fillna(0).astype(int)

    return train, test