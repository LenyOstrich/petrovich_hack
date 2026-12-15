import re
from pathlib import Path
from collections.abc import Iterable
import pandas as pd
from docx import Document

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

STRIKE_RE = re.compile(r"~~.*?~~", re.DOTALL)
KEY_RE = re.compile(r"(INITIATIVE-\d+)", re.I)


def _extract_key(path: Path) -> str | None:
    m = KEY_RE.search(path.stem)
    return m.group(1).upper() if m else None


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

    n_reqs = n_reqs_p1 = n_reqs_struck = 0
    if doc.tables:
        for row in doc.tables[0].rows[1:]:
            cells = [c.text.strip() for c in row.cells]
            if len(cells) < 3 or not cells[2]:
                continue
            n_reqs += 1
            if "1" in cells[1]:
                n_reqs_p1 += 1
            struck = "~~" in cells[2]
            if not struck:
                for p in row.cells[2].paragraphs:
                    if any(run.font.strike for run in p.runs):
                        struck = True
                        break
            if struck:
                n_reqs_struck += 1

    n_stakeholders = max(0, len(doc.tables[1].rows) - 1) if len(doc.tables) > 1 else 0
    n_risks = max(0, len(doc.tables[2].rows) - 1) if len(doc.tables) > 2 else 0

    sys_hits = re.findall(r"ут\s+\w+|зуп|wms\s+\w+|цфс", full_lower)
    n_systems_mentioned = len(set(sys_hits))
    sys_mentions = len(sys_hits)

    n_jira_links = len(re.findall(r"jira\.petrovich\.tech/browse/\w+", full_text, re.I))
    n_conf_links = len(re.findall(r"confluence\.petrovich\.tech", full_text, re.I))
    n_initiative_refs = len(re.findall(r"INITIATIVE-\d+", full_text, re.I))

    n_struck_chars = sum(len(m.group()) for m in STRIKE_RE.finditer(full_text))
    n_instr = len(re.findall(r"ИН[-_]?\d+", full_text))

    return {
        "doc_n_paras": n_paras,
        "doc_n_tables": n_tables,
        "doc_text_len": text_len,
        "doc_n_words": n_words,
        "doc_n_headings": n_headings,
        "doc_fill_ratio": round(sum(section_present.values()) / max(len(SECTION_PATTERNS), 1), 3),
        **section_present,
        "doc_n_reqs": n_reqs,
        "doc_n_reqs_p1": n_reqs_p1,
        "doc_n_reqs_struck": n_reqs_struck,
        "doc_req_complexity": n_reqs + n_reqs_struck,
        "doc_n_stakeholders": n_stakeholders,
        "doc_n_systems_mentioned": n_systems_mentioned,
        "doc_sys_mentions": sys_mentions,
        "doc_n_jira_links": n_jira_links,
        "doc_n_conf_links": n_conf_links,
        "doc_n_initiative_refs": n_initiative_refs,
        "doc_n_risks": n_risks,
        "doc_has_constraints": section_present.get("has_constraints", 0),
        "doc_has_struck": int(n_struck_chars > 50),
        "doc_n_struck_chars": n_struck_chars,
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

    rows = []
    errors = []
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
        # key первым столбцом
        cols = ["Key", "source_file"] + [c for c in df.columns if c not in ("Key", "source_file")]
        df = df[cols]

    if errors:
        print(f"Failed on {len(errors)} files:")
        for err in errors:
            print(f"  {err['source_file']}: {err['error']}")

    return df