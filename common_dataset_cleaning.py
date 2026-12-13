import pandas as pd
import re


SIZE_ORDER = {"XS": 0, "S": 1, "M": 2, "L": 3, "XL": 4, "extreme L": 5}

LEAK_COLUMNS = [
    "Размер (заявленный на старте)",
    "Трудозатраты (в часах)",
    "Lead time",
    "Status",
    "Дата выкладки",
    "Time in UAT",
    "Time in Progress",
    "Ссылка на концепцию",
    "issuetype",
]

RENAME_MAP = {
    "Размер итоговый": "target",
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
    # Чтение с указанного листа
    df = pd.read_excel(path, sheet_name=sheet_name, dtype=str)

    # Удаление утечек
    df = df.drop(columns=[c for c in LEAK_COLUMNS if c in df.columns], errors="raise")

    # 2. Переименование
    df = df.rename(columns=RENAME_MAP)

    # final: оставляем только не-финальные строки, колонку дропаем
    if "final" in df.columns:
        df = df[df["final"].isna()].drop(columns=["final"]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    df["has_long_summary"] = (df["Summary"].fillna("").str.len() > 100).astype(int)
    df["Summary"] = df["Summary"].apply(clean_and_truncate)

    df["lead_team"] = (
        df["lead_team"]
        .replace("", pd.NA)
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.casefold()
    )

    df["Stream"] = (
        df["Stream"]
        .replace("", pd.NA).fillna("unknown").astype(str)
        .str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    )

    teams_norm = (
        df["team_performer"]
        .replace("", pd.NA).fillna("unknown").astype(str)
        .str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    )

    for col in ["performer", "client"]:
        df[col] = (
            df[col]
            .replace("", pd.NA)
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.casefold()
        )

    is_multi = teams_norm.str.contains(",", na=False)
    df["is_multiteam"] = is_multi.astype(int)
    df["team_performer"] = teams_norm.where(~is_multi, "multiteam")

    # information_system_list + is_multi_system
    system_norm = (
        df["Information System"]
        .replace("", pd.NA).fillna("unknown").astype(str)
        .str.strip().str.replace(r"\s+", " ", regex=True)
    )
    df["Information System"] = system_norm.apply(
        lambda s: [] if s == "unknown" else [t.strip() for t in s.split(",") if t.strip()]
    )
    df["is_multi_system"] = (df["Information System"].apply(len) > 1).astype(int)

    # target: 47 NaN на листе 1 и 21 493 на листе 2 → дропаем строки без таргета
    df["target"] = df["target"].replace("", pd.NA).str.strip()
    df = df.dropna(subset=["target"]).reset_index(drop=True)

    df["target"] = df["target"].map(SIZE_ORDER)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), "target"]
        raise ValueError(f"Неизвестные значения target: {bad.unique()}")

    # 8. Проверки
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Пропали колонки после очистки: {missing}")

    return df