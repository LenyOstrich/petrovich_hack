import pandas as pd
import re


SIZE_ORDER = {"XS": 0, "S": 1, "M": 2, "L": 3, "XL": 4, "EXTREME L": 5, "UNKNOWN": -1}

LEAK_COLUMNS = [
    "Размер итоговый",          # утечка (итоговый = следствие)
    "Размер (заявленный на старте)",
    "Lead time",                 # ← было "Трудозатраты (в часах)"
    "Status",
    "Дата выкладки",
    "Time in UAT",
    "Time in Progress",
    "Ссылка на концепцию",
    "issuetype",
]

RENAME_MAP = {
    "Трудозатраты (в часах)": "target",                       # ← таргет
    "Размер (заявленный на старте)": "size_start",  # ← признак
    "Аналитик ини / исполнитель задачи": "performer",
    "Команда исполнитель": "team_performer",
    "Заказчик": "client",
    "Лидирующая команда": "lead_team",
    "Stream инициатор": "Stream",
    "выборка для финала": "final",
    "Дата взятия в работу": "_date_taken",
}

EXPECTED_COLUMNS = [
    "Key", "Summary", "target", "performer", "team_performer",
    "client", "lead_team", "Stream", "Information System"
]


def clean_and_truncate(text, max_len=100):
    if not isinstance(text, str):
        return text
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)  # всё не-слово → пробел
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0]


def load_and_clean(path: str, sheet_name=0) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name, dtype=str)

    df = df[df["Key"].str.startswith("INITIATIVE-", na=False)].copy()

    df = df.drop(columns=[c for c in LEAK_COLUMNS if c in df.columns], errors="raise")
    df = df.rename(columns=RENAME_MAP)

    if "final" in df.columns:
        df = df[df["final"].isna()].drop(columns=["final"]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    df["Summary"] = df["Summary"].apply(clean_and_truncate)

    df["lead_team"] = (
        df["lead_team"].replace("", pd.NA).fillna("unknown").astype(str)
        .str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    )
    df["Stream"] = (
        df["Stream"].replace("", pd.NA).fillna("unknown").astype(str)
        .str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    )

    teams_norm = (
        df["team_performer"].replace("", pd.NA).fillna("unknown").astype(str)
        .str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    )
    for col in ["performer", "client"]:
        df[col] = (
            df[col].replace("", pd.NA).fillna("unknown").astype(str)
            .str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
        )

    is_multi = teams_norm.str.contains(",", na=False)
    df["is_multiteam"] = is_multi.astype(int)
    df["team_performer"] = teams_norm.where(~is_multi, "multiteam")

    system_norm = (
        df["Information System"].replace("", pd.NA).fillna("unknown").astype(str)
        .str.strip().str.replace(r"\s+", " ", regex=True)
    )
    df["Information System"] = system_norm.apply(
        lambda s: [] if s == "unknown" else [t.strip() for t in s.split(",") if t.strip()]
    )
    df["is_multi_system"] = (df["Information System"].apply(len) > 1).astype(int)

    # target = Lead time → float
    df["target"] = df["target"].str.replace(",", ".", regex=False).pipe(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["target"]).reset_index(drop=True)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Пропали колонки после очистки: {missing}")

    return df


def aggregate_by_key(df: pd.DataFrame, key_col: str = "Key",
                     target_col: str = "target") -> pd.DataFrame:
    """
    Схлопывает этапы одной инициативы в одну строку:
      - target: сумма
      - _date_taken: min (первая дата взятия в работу)
      - остальные: first
    """
    df = df.copy()
    df["_date_taken"] = pd.to_datetime(
        df["_date_taken"], format="%d/%b/%y %H:%M", errors="coerce"
    )

    agg = {c: "first" for c in df.columns if c not in (key_col, target_col, "_date_taken")}
    agg[target_col] = "sum"
    agg["_date_taken"] = "min"

    out = df.groupby(key_col, as_index=False, sort=False).agg(agg)

    # вернуть _date_taken в исходный строковый формат (как ждёт temporal_split)
    out["_date_taken"] = out["_date_taken"].dt.strftime("%d/%b/%y %H:%M")

    return out.reset_index(drop=True)