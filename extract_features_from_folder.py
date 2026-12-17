import re
from pathlib import Path
from collections.abc import Iterable
import pandas as pd
from docx import Document


KEY_RE = re.compile(r"(INITIATIVE-\d+)", re.I)

SECTION_PATTERNS = {
    "problem":        r"1\.?\s*Проблемы?\s+и\s+цели|текущая\s+проблема",
    "goals":          r"1\.2|цели\s+бизнеса|метрики",
    "requirements":   r"2\.?\s*Пользовательские\s+требования",
    "stakeholders":   r"3\.?\s*Стейкхолдеры|заинтересованные",
    "systems":        r"4\.?\s*Какие\s+информационные\s+системы|информационные\s+системы",
    "as_is":          r"как\s+процесс\s+выглядит\s+сейчас|as[-_]?is",
    "to_be":          r"как\s+должен\s+выглядеть|to[-_]?be",
    "business_rules": r"5\.2|бизнес[- ]?правила",
    "constraints":    r"5\.3|ограничения",
    "risks":          r"5\.4|риски|предполагаемые\s+риски",
}

STRONG_IMPACT = {"сильное", "высокое", "высокая", "высокий", "сильная"}
HIGH_PROB = {"высокая", "высокий", "высокое"}


def _extract_key(path: Path) -> str | None:
    m = KEY_RE.search(path.stem)
    return m.group(1).upper() if m else None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def _find_table_by_header(doc, header_keywords: Iterable[str]):
    kws = [_norm(k) for k in header_keywords]
    for table in doc.tables:
        if not table.rows:
            continue
        first = [_norm(c.text) for c in table.rows[0].cells]
        first_join = " | ".join(first)
        if any(kw in first_join for kw in kws):
            return table, first
    return None, None


def _table_rows(table, min_cols=1):
    if table is None:
        return
    for row in table.rows[1:]:
        cells = [c.text.strip() for c in row.cells]
        if len(cells) >= min_cols and any(cells):
            yield cells


def extract_features(docx_path: str | Path) -> dict:
    doc = Document(docx_path)
    paras = [p for p in doc.paragraphs if p.text.strip()]
    full_text = "\n".join(p.text for p in paras)
    full_lower = full_text.lower()

    n_paras = len(paras)
    n_tables = len(doc.tables)
    text_len = len(full_text)
    n_words = len(full_text.split())
    n_headings = sum(1 for p in paras if p.style and "Heading" in (p.style.name or ""))

    section_present = {
        f"has_{name}": int(bool(re.search(pat, full_lower, re.I)))
        for name, pat in SECTION_PATTERNS.items()
    }

    # заполненность: доля заголовков с непустым текстом
    headings = [p for p in paras if p.style and "Heading" in (p.style.name or "")]
    filled_headings = 0
    for i, h in enumerate(headings):
        idx = paras.index(h)
        nxt = headings[i + 1] if i + 1 < len(headings) else None
        end = paras.index(nxt) if nxt is not None else len(paras)
        if any(p.text.strip() for p in paras[idx + 1:end]):
            filled_headings += 1
    doc_fill_ratio = round(filled_headings / max(len(headings), 1), 3)

    # длина текста под каждым заголовком
    heading_lens = []
    for i, h in enumerate(headings):
        start = paras.index(h) + 1
        end = paras.index(headings[i + 1]) if i + 1 < len(headings) else len(paras)
        chunk = "\n".join(p.text for p in paras[start:end] if p.text.strip())
        if chunk:
            heading_lens.append(len(chunk))
    doc_heading_avg_len = round(sum(heading_lens) / max(len(heading_lens), 1), 1)
    doc_heading_max_len = max(heading_lens) if heading_lens else 0

    # таблица требований
    req_table, _ = _find_table_by_header(doc, ["описание требования", "требование", "приоритет"])
    n_reqs = n_reqs_p1 = 0
    req_lens = []
    if req_table is not None:
        for cells in _table_rows(req_table, min_cols=3):
            desc = cells[2] if len(cells) >= 3 else cells[-1]
            if not desc:
                continue
            n_reqs += 1
            if len(cells) >= 2 and cells[1].strip() == "1":
                n_reqs_p1 += 1
            req_lens.append(len(desc))
    doc_req_avg_len = round(sum(req_lens) / max(len(req_lens), 1), 1)
    doc_req_max_len = max(req_lens) if req_lens else 0

    # стейкхолдеры
    st_table, _ = _find_table_by_header(doc, ["стейкхолдер", "роль в процессе", "заинтересованные"])
    n_stakeholders = sum(1 for _ in _table_rows(st_table, min_cols=2)) if st_table else 0

    # риски
    risk_table, _ = _find_table_by_header(doc, ["описание риска", "риск", "вероятность"])
    n_risks = n_risks_strong = 0
    for cells in _table_rows(risk_table, min_cols=2) if risk_table else []:
        desc = cells[1] if len(cells) >= 2 else ""
        if not desc:
            continue
        n_risks += 1
        impact = _norm(cells[2]) if len(cells) >= 3 else ""
        prob = _norm(cells[3]) if len(cells) >= 4 else ""
        if any(k in impact for k in STRONG_IMPACT) or any(k in prob for k in HIGH_PROB):
            n_risks_strong += 1

    # опциональные разделы, кроме рисков
    opt_lens = []
    opt_started = False
    cur_buf = []
    for p in paras:
        txt = p.text.strip()
        is_heading = p.style and "Heading" in (p.style.name or "")
        is_opt_start = bool(re.match(r"5\.?\s*Опциональные", txt, re.I))
        is_risk = bool(re.search(SECTION_PATTERNS["risks"], txt, re.I))
        if is_opt_start:
            opt_started = True
            continue
        if opt_started and is_heading:
            if cur_buf:
                opt_lens.append(len("\n".join(cur_buf)))
                cur_buf = []
            if is_risk:
                opt_started = False
            continue
        if opt_started and txt and not is_heading:
            cur_buf.append(txt)
    if cur_buf:
        opt_lens.append(len("\n".join(cur_buf)))
    doc_opt_avg_len = round(sum(opt_lens) / max(len(opt_lens), 1), 1)

    # прочее
    n_systems_mentioned = len(set(re.findall(r"ут\s+\w+|зуп|wms\s+\w+|цфс", full_lower)))
    sys_mentions = len(re.findall(r"ут\s+\w+|зуп|wms\s+\w+|цфс", full_lower))
    n_jira_links = len(re.findall(r"jira\.petrovich\.tech/browse/\w+", full_text, re.I))
    n_conf_links = len(re.findall(r"confluence\.petrovich\.tech", full_text, re.I))
    n_initiative_refs = len(re.findall(r"INITIATIVE-\d+", full_text, re.I))
    n_instr = len(re.findall(r"ИН[-_]?\d+", full_text))

    return {
        "doc_n_paras": n_paras,
        "doc_n_tables": n_tables,
        "doc_text_len": text_len,
        "doc_n_words": n_words,
        "doc_n_headings": n_headings,
        "doc_fill_ratio": doc_fill_ratio,
        "doc_heading_avg_len": doc_heading_avg_len,
        "doc_heading_max_len": doc_heading_max_len,
        **section_present,
        "doc_n_reqs": n_reqs,
        "doc_n_reqs_p1": n_reqs_p1,
        "doc_req_avg_len": doc_req_avg_len,
        "doc_req_max_len": doc_req_max_len,
        "doc_n_stakeholders": n_stakeholders,
        "doc_n_risks": n_risks,
        "doc_n_risks_strong": n_risks_strong,
        "doc_risk_strong_share": round(n_risks_strong / max(n_risks, 1), 3),
        "doc_opt_avg_len": doc_opt_avg_len,
        "doc_n_systems_mentioned": n_systems_mentioned,
        "doc_sys_mentions": sys_mentions,
        "doc_n_jira_links": n_jira_links,
        "doc_n_conf_links": n_conf_links,
        "doc_n_initiative_refs": n_initiative_refs,
        "doc_n_instructions": n_instr,
        "doc_has_doc_changes": int(bool(re.search(r"правим\s+документы|инструкция", full_lower))),
        "doc_has_auto": int(bool(re.search(r"автоматическ|без\s+участия\s+оператор", full_lower))),
        "doc_has_manual": int(bool(re.search(r"вручную|ручн|оператор", full_lower))),
        "doc_has_multistep": int(bool(re.search(r"обработк[аи]\s+[«\"]?редактировать|ввод\s+на\s+основании", full_lower))),
    }


def extract_features_from_folder(
    folder: str | Path,
    recursive: bool = False,
    extensions: Iterable[str] = (".docx",),
) -> pd.DataFrame:
    folder = Path(folder)
    pattern = "**/*" if recursive else "*"
    files = [
        p for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in extensions and not p.name.startswith("~$")
    ]

    rows, errors = [], []
    for path in sorted(files):
        key = _extract_key(path)
        try:
            feats = extract_features(path)
            feats["Key"] = key
            feats["source_file"] = path.name
            rows.append(feats)
        except Exception as e:
            errors.append({"Key": key, "source_file": path.name, "error": str(e)})

    df = pd.DataFrame(rows)
    if not df.empty:
        cols = ["Key", "source_file"] + [c for c in df.columns if c not in ("Key", "source_file")]
        df = df[cols]

    if errors:
        print(f"Failed on {len(errors)} files:")
        for err in errors:
            print(f"  {err['source_file']}: {err['error']}")

    return df