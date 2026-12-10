"""Словарь синонимов и жаргона (раздел 6 ТЗ).

Формат: UTF-8 с BOM, «;», колонки Термин;Значение;Коды ОКПД2;Дата.
Файл перечитывается при каждом обращении — его можно править вручную.
"""
from __future__ import annotations

import csv
import datetime as dt
import threading
from dataclasses import dataclass
from pathlib import Path

from .normalize import normalize, prepare

COLUMNS = ["Термин", "Значение", "Коды ОКПД2", "Дата"]
_write_lock = threading.Lock()


@dataclass
class Synonym:
    term: str
    meaning: str
    codes: list[str]
    date: str


def _key(term: str) -> str:
    return " ".join(prepare(term).split())


def read_synonyms(path: Path) -> dict[str, Synonym]:
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, Synonym] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            term = _key(r.get("Термин") or "")
            if not term:
                continue
            codes = [c.strip() for c in (r.get("Коды ОКПД2") or "").split(",") if c.strip()]
            out[term] = Synonym(term, (r.get("Значение") or "").strip(), codes, (r.get("Дата") or "").strip())
    return out


def find_synonyms(description: str, path: Path) -> list[Synonym]:
    """Синонимы, применимые к вводу: совпадение всей фразы или отдельной леммы."""
    syns = read_synonyms(path)
    if not syns:
        return []
    key = _key(description)
    found: list[Synonym] = []
    if key in syns:
        found.append(syns[key])
    lemmas = set(normalize(description).core)
    words = set(key.split())
    for term, s in syns.items():
        if s in found:
            continue
        t_lemmas = set(normalize(term).core)
        if term in words or (t_lemmas and t_lemmas <= lemmas):
            found.append(s)
    return found


def save_synonym(path: Path, term: str, meaning: str, codes: list[str], valid_codes: set[str] | dict,
                 date: dt.date | None = None) -> Synonym:
    """Добавить или обновить термин. Все коды должны быть в okpd2.csv."""
    term = _key(term)
    if not term:
        raise ValueError("Пустой термин")
    bad = [c for c in codes if c not in valid_codes]
    if bad:
        raise ValueError(f"Коды отсутствуют в okpd2.csv: {', '.join(bad)}")
    path = Path(path)
    s = Synonym(term, meaning.strip(), list(dict.fromkeys(codes)), (date or dt.date.today()).isoformat())
    with _write_lock:
        syns = read_synonyms(path)
        syns[term] = s
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(COLUMNS)
            for x in syns.values():
                w.writerow([x.term, x.meaning, ",".join(x.codes), x.date])
        tmp.replace(path)
    return s
