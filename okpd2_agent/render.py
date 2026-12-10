"""Сборка таблицы ответа (раздел 5 ТЗ). Наименования — только из okpd2.csv."""
from __future__ import annotations

from dataclasses import dataclass

from .data_loader import Data
from .ranking import ModelAnswer

COLUMNS = ("Оценка", "Код ОКПД2", "Наименование кода", "Комментарий")
NONLEAF_PREFIX = "Неконечный код, дочерние: "


@dataclass
class ResultRow:
    grade: str
    code: str
    name: str
    comment: str

    def as_dict(self) -> dict:
        return dict(zip(COLUMNS, (self.grade, self.code, self.name, self.comment)))


def nonleaf_mark(data: Data, code: str) -> str:
    return NONLEAF_PREFIX + ", ".join(data.children.get(code, [])) + "."


def build_rows(data: Data, ans: ModelAnswer) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for x in ans.rows:
        if x.code not in data.codes:  # повторная защита: код только из справочника
            continue
        comment = x.comment
        if not data.is_leaf(x.code):
            if comment.lower().startswith("неконечный код"):
                # убрать вариант модели — отметку формирует программа
                comment = comment.split(".", 1)[1].strip() if "." in comment else ""
            comment = (nonleaf_mark(data, x.code) + " " + comment).strip()
        rows.append(ResultRow(x.grade, x.code, data.name(x.code), comment))
    return rows


def confirmation_text(term: str, meaning: str) -> str:
    return (f"Слова «{term}» нет в справочных данных. Варианты подобраны агентом в предположении, "
            f"что это «{meaning}». Предположение верно?")


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def to_markdown(rows: list[ResultRow], remark: str = "", confirmation: str = "") -> str:
    out: list[str] = []
    if remark:
        out += [f"> {remark}", ""]
    out.append("| " + " | ".join(COLUMNS) + " |")
    out.append("| " + " | ".join("---" for _ in COLUMNS) + " |")
    for r in rows:
        out.append("| " + " | ".join(_md_escape(v) for v in (r.grade, r.code, r.name, r.comment)) + " |")
    if confirmation:
        out += ["", f"{confirmation} **Да / Нет**"]
    return "\n".join(out)


def to_text(rows: list[ResultRow], remark: str = "", confirmation: str = "") -> str:
    """Простой текстовый вывод для консоли."""
    out: list[str] = []
    if remark:
        out += [f"Замечание: {remark}", ""]
    for r in rows:
        out.append(f"[{r.grade or '—'}] {r.code}  {r.name}")
        if r.comment:
            out.append(f"    {r.comment}")
    if confirmation:
        out += ["", f"{confirmation} Да / Нет"]
    return "\n".join(out)
