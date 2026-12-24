"""
Сбор данных для инференса:
  - строки сырого .xls, где 'выборка для финала' == 'Да'
  - копирует .docx из папки «Концепции», в имени которых встречается Key
  - результат: excel + папка с docx рядом с текущим ноутбуком

Использование (в ячейке ноутбука):
    from build_inference_dataset import build_inference_dataset
    df_inference, matched = build_inference_dataset()
    # или с параметрами:
    df_inference, matched = build_inference_dataset(
        xls_path="Хакатон_инициативы.xls",
        sheet_name=0,
        concepts_dir="Концепции",
    )
"""

import re
import shutil
import unicodedata
from pathlib import Path

import pandas as pd

# ---------- имена колонок в сыром .xls ----------
RAW_FINAL_COL   = "выборка для финала"
RAW_KEY_COL     = "Key"
RAW_SUMMARY_COL = "Summary"

# ---------- те же константы, что в common_dataset_cleaning ----------
LEAK_COLUMNS = [
    "Размер итоговый",
    "Размер (заявленный на старте)",
    "Lead time",
    "Status",
    "Дата выкладки",
    "Time in UAT",
    "Time in Progress",
    "Ссылка на концепцию",
    "issuetype",
]

RENAME_MAP = {
    "Трудозатраты (в часах)": "target",
    "Размер (заявленный на старте)": "size_start",
    "Аналитик ини / исполнитель задачи": "performer",
    "Команда исполнитель": "team_performer",
    "Заказчик": "client",
    "Лидирующая команда": "lead_team",
    "Stream инициатор": "Stream",
    "выборка для финала": "final",
    "Дата взятия в работу": "_date_taken",
}


def _clean_and_truncate(text, max_len=100):
    if not isinstance(text, str):
        return text
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0]


def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_raw_final(path: str, sheet_name=0) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name, dtype=str)

    final_norm = (
        df[RAW_FINAL_COL].replace("", pd.NA).fillna("Нет").astype(str)
        .str.strip().str.casefold()
    )
    df = df[final_norm.isin(["да", "yes", "true", "1"])].reset_index(drop=True)
    df["final"] = "да"
    print(f"Строк с '{RAW_FINAL_COL}' == Да: {len(df)}")

    df = df.drop(columns=[c for c in LEAK_COLUMNS if c in df.columns])
    df = df.rename(columns=RENAME_MAP)

    df["Summary"] = df[RAW_SUMMARY_COL].apply(_clean_and_truncate)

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

    df["target"] = (
        df["target"].astype(str).str.replace(",", ".", regex=False)
        .pipe(pd.to_numeric, errors="coerce")
    )
    return df


def _copy_concept_docs(keys, src_dir: Path, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    docx_files = [p for p in src_dir.rglob("*.docx") if p.is_file()]
    print(f".docx в '{src_dir}': {len(docx_files)}")

    file_index = {_norm_name(p.stem): p for p in docx_files}
    file_names_norm = list(file_index.items())

    matched, unmatched = [], []
    for key in keys:
        key_norm = _norm_name(key)
        p = file_index.get(key_norm)
        if p is None:
            for fname_norm, fpath in file_names_norm:
                if key_norm and key_norm in fname_norm:
                    p = fpath
                    break
        if p is None:
            unmatched.append(key)
            continue
        dst = out_dir / p.name
        if not dst.exists():
            shutil.copy2(p, dst)
        matched.append((key, str(p), dst.name))

    print(f"Скопировано: {len(matched)} / {len(keys)}; не найдено: {len(unmatched)}")
    if unmatched:
        print("Не найдены (примеры):", unmatched[:10])
    return pd.DataFrame(matched, columns=["Key", "source_path", "copied_name"])


def build_inference_dataset(
    xls_path: str = "Хакатон_инициативы.xls",
    sheet_name: int = 0,
    concepts_dir: str = "Концепции",
    out_excel: str = "df_inference_final_yes.xlsx",
    out_docs_dir: str = "Концепции_final_yes",
    base_dir: Path | None = None,
):
    """
    Возвращает df_inference.
    Рядом с ноутбуком создаёт:
      - df_inference_final_yes.xlsx
      - папку Концепции_final_yes/ с .docx, относящимися к final-инициативам
    """
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    xls_path = base / xls_path if not Path(xls_path).is_absolute() else Path(xls_path)
    src_dir  = base / concepts_dir if not Path(concepts_dir).is_absolute() else Path(concepts_dir)
    out_docs = base / out_docs_dir
    out_xlsx = base / out_excel

    df = _load_raw_final(str(xls_path), sheet_name=sheet_name)

    keys = df[RAW_KEY_COL].dropna().astype(str).unique().tolist()
    print("Уникальных Key:", len(keys))

    matched_df = _copy_concept_docs(keys, src_dir, out_docs)   # внутри печатает статистику

    df.to_excel(out_xlsx, index=False)
    print(f"Сохранено: {out_xlsx.name}, папка {out_docs.name}/")
    print(f"Файлов .docx скопировано: {len(matched_df)}")

    return df