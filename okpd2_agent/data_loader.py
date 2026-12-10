"""Загрузка CSV, индексы и иерархия ОКПД2 (раздел 3 ТЗ).

Все коды читаются как строки. Источник истины — только okpd2.csv.
Индексы лемм кэшируются в pickle (пересобираются при изменении CSV).
"""
from __future__ import annotations

import csv
import hashlib
import logging
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import lemma_set

log = logging.getLogger(__name__)

OKPD_FILE = "okpd2.csv"
REGISTRY_FILE = "okpd2_tnved.csv"
PAIRS_FILE = "okpd2_tnved_pairs.csv"
CACHE_VERSION = 4


class DataError(RuntimeError):
    """Не найдены или повреждены файлы данных."""


@dataclass
class OkpdCode:
    code: str
    name: str
    parent: str
    level: int


@dataclass
class Pair:
    okpd: str
    tnved: str
    records: int
    names: int
    examples: str


@dataclass
class Data:
    codes: dict[str, OkpdCode] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=dict)
    code_lemmas: dict[str, frozenset[str]] = field(default_factory=dict)
    code_index: dict[str, set[str]] = field(default_factory=dict)  # лемма → коды
    # реестр (колонки как параллельные списки — экономия памяти)
    reg_name: list[str] = field(default_factory=list)
    reg_okpd: list[str] = field(default_factory=list)
    reg_tnved: list[str] = field(default_factory=list)
    reg_records: list[int] = field(default_factory=list)
    reg_lemmas: list[frozenset[str]] = field(default_factory=list)
    reg_index: dict[str, list[int]] = field(default_factory=dict)  # лемма → номера строк
    pairs: list[Pair] = field(default_factory=list)
    pairs_by_okpd: dict[str, list[Pair]] = field(default_factory=dict)
    vocab: set[str] = field(default_factory=set)
    lemma_df: dict[str, int] = field(default_factory=dict)  # в скольких кодах встречается лемма

    # --- иерархия -------------------------------------------------------
    def exists(self, code: str) -> bool:
        return code in self.codes

    def is_leaf(self, code: str) -> bool:
        return not self.children.get(code)

    def name(self, code: str) -> str:
        return self.codes[code].name

    def parent_chain(self, code: str) -> list[OkpdCode]:
        """Цепочка родителей от непосредственного до уровня 1."""
        chain: list[OkpdCode] = []
        cur = self.codes.get(code)
        while cur and cur.parent:
            cur = self.codes.get(cur.parent)
            if cur:
                chain.append(cur)
        return chain

    def descendants(self, code: str) -> list[str]:
        out: list[str] = []
        stack = list(reversed(self.children.get(code, [])))
        while stack:
            c = stack.pop()
            out.append(c)
            stack.extend(reversed(self.children.get(c, [])))
        return out

    @property
    def leaf_count(self) -> int:
        return sum(1 for c in self.codes if self.is_leaf(c))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise DataError(f"Не найден файл данных: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _fingerprint(data_dir: Path) -> str:
    h = hashlib.sha1(str(CACHE_VERSION).encode())
    for name in (OKPD_FILE, REGISTRY_FILE, PAIRS_FILE):
        p = data_dir / name
        if not p.exists():
            raise DataError(f"Не найден файл данных: {p}")
        st = p.stat()
        h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def _build(data_dir: Path) -> Data:
    d = Data()
    # --- справочник
    for r in _read_csv(data_dir / OKPD_FILE):
        code = (r.get("Код") or "").strip()
        if not code:
            continue
        d.codes[code] = OkpdCode(
            code=code,
            name=(r.get("Название") or "").strip(),
            parent=(r.get("Родитель") or "").strip(),
            level=int((r.get("Уровень") or "0").strip() or 0),
        )
    if not d.codes:
        raise DataError(f"Файл {OKPD_FILE} пуст или имеет неверный формат")
    children: dict[str, list[str]] = defaultdict(list)
    for c in d.codes.values():
        if c.parent:
            children[c.parent].append(c.code)
    d.children = dict(children)
    index: dict[str, set[str]] = defaultdict(set)
    for c in d.codes.values():
        lem = lemma_set(c.name)
        d.code_lemmas[c.code] = lem
        for l in lem:
            index[l].add(c.code)
    d.code_index = dict(index)
    d.lemma_df = {l: len(cs) for l, cs in d.code_index.items()}

    # --- реестр
    reg_index: dict[str, list[int]] = defaultdict(list)
    for r in _read_csv(data_dir / REGISTRY_FILE):
        name = (r.get("Наименование") or "").strip()
        okpd = (r.get("ОКПД2") or "").strip()
        if not name or not okpd:
            continue
        i = len(d.reg_name)
        d.reg_name.append(name)
        d.reg_okpd.append(okpd)
        d.reg_tnved.append("".join(ch for ch in (r.get("ТН ВЭД") or "") if ch.isdigit()))
        try:
            d.reg_records.append(int((r.get("Записей в реестре") or "1").strip() or 1))
        except ValueError:
            d.reg_records.append(1)
        lem = lemma_set(name)
        d.reg_lemmas.append(lem)
        for l in lem:
            reg_index[l].append(i)
    d.reg_index = dict(reg_index)

    # --- пары
    by_okpd: dict[str, list[Pair]] = defaultdict(list)
    for r in _read_csv(data_dir / PAIRS_FILE):
        okpd = (r.get("ОКПД2") or "").strip()
        tn = "".join(ch for ch in (r.get("ТН ВЭД") or "") if ch.isdigit())
        if not okpd or not tn:
            continue
        p = Pair(
            okpd=okpd,
            tnved=tn,
            records=int((r.get("Записей в реестре") or "0").strip() or 0),
            names=int((r.get("Разных наименований") or "0").strip() or 0),
            examples=(r.get("Примеры наименований") or "").strip(),
        )
        d.pairs.append(p)
        by_okpd[okpd].append(p)
    d.pairs_by_okpd = dict(by_okpd)

    d.vocab = set(d.code_index) | set(d.reg_index)
    return d


_CACHE: dict[str, Data] = {}


def load_data(data_dir: Path, cache_dir: Path | None = None) -> Data:
    """Загрузить данные (один раз за процесс; на диске — pickle-кэш)."""
    data_dir = Path(data_dir)
    fp = _fingerprint(data_dir)
    key = f"{data_dir.resolve()}:{fp}"
    if key in _CACHE:
        return _CACHE[key]
    cache_file = Path(cache_dir) / f"index_{fp}.pkl" if cache_dir else None
    data: Data | None = None
    if cache_file and cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                data = pickle.load(f)
        except Exception as e:  # повреждённый кэш — пересобрать
            log.warning("Кэш индексов не прочитан (%s), пересборка", e)
    if data is None:
        data = _build(data_dir)
        if cache_file:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                for old in cache_file.parent.glob("index_*.pkl"):
                    old.unlink(missing_ok=True)
                with open(cache_file, "wb") as f:
                    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            except OSError as e:
                log.warning("Не удалось сохранить кэш: %s", e)
    _CACHE[key] = data
    return data
