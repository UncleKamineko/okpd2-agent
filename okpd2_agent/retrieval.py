"""Детерминированный поиск кандидатов (раздел 4, шаги 1–5 ТЗ)."""
from __future__ import annotations

import difflib
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .data_loader import Data
from .normalize import PREFIXES, Normalized, normalize
from .synonyms import Synonym, find_synonyms

TECH_CONTEXTS = {"пневматический", "гидравлический", "электрический"}


class TnvedFormatError(ValueError):
    pass


def clean_tnved(tnved: str | None) -> str | None:
    """Оставить только цифры; 4–10 цифр, иначе ошибка формата. Пусто — None."""
    if tnved is None or not str(tnved).strip():
        return None
    digits = re.sub(r"\D", "", str(tnved))
    if not 4 <= len(digits) <= 10:
        raise TnvedFormatError("Код ТН ВЭД должен содержать от 4 до 10 цифр")
    return digits


@dataclass
class Candidate:
    code: str
    name: str
    level: int
    is_leaf: bool
    lex_score: float = 0.0
    lex_coverage: float = 0.0       # доля веса терминов в наименовании или у родителей
    own_coverage: float = 0.0       # доля веса терминов в собственном наименовании
    reg_records: int = 0            # записей реестра с похожими наименованиями
    reg_rows: int = 0
    reg_weight: float = 0.0
    reg_examples: list[str] = field(default_factory=list)
    pair_records: int = 0           # записей реестра по паре с указанным ТН ВЭД
    pair_tnved: list[str] = field(default_factory=list)
    pair_match: str = ""            # точное | по началу | 4 знака
    sources: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)
    score: float = 0.0

    def to_prompt(self, data: Data) -> dict:
        d = {
            "code": self.code,
            "name": self.name,
            "leaf": self.is_leaf,
            "hierarchy": [f"{p.code} {p.name}" for p in data.parent_chain(self.code)],
            "sources": sorted(self.sources),
        }
        if not self.is_leaf:
            d["children"] = [f"{c} {data.name(c)}" for c in data.children.get(self.code, [])]
        else:
            sib = siblings(data, self.code)
            if sib:
                d["siblings"] = [f"{c} {data.name(c)}" for c in sib]
        if self.reg_records:
            d["registry_records"] = self.reg_records
            d["registry_examples"] = self.reg_examples[:3]
        if self.pair_match:
            d["tnved_pair"] = {"match": self.pair_match, "records": self.pair_records,
                               "tnved": self.pair_tnved[:3]}
        if self.notes:
            d["notes"] = self.notes[:4]
        return d


@dataclass
class Retrieval:
    description: str
    tnved: str | None
    query: Normalized
    terms: list[str]                       # основные термины поиска (после исправлений и синонимов)
    corrections: dict[str, str]            # опечатка → исправление
    unknown: list[str]                     # термины, которых нет в данных
    synonyms: list[Synonym]
    candidates: list[Candidate]
    extra_queries: list[str] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def all_unknown(self) -> bool:
        """Ни одного слова ввода нет ни в данных, ни в словаре — режим предположения."""
        return bool(self.query.core) and not self.synonyms and len(self.unknown) == len(self.query.core)

    def candidate(self, code: str) -> Candidate | None:
        return next((c for c in self.candidates if c.code == code), None)

    def allowed_codes(self, data: Data) -> set[str]:
        """Коды, которые модель может выбрать: кандидаты, дочерние коды неконечных
        кандидатов и соседи конечных (все они переданы модели с наименованиями)."""
        allowed = {c.code for c in self.candidates}
        for c in self.candidates:
            allowed.update(data.children.get(c.code, []) if not c.is_leaf else siblings(data, c.code))
        return allowed


MAX_SIBLINGS = 12

# Разделы ОКПД2 с 33 — услуги и работы. Если ввод не про услугу, их вес снижается:
# «привод дверей» не должен приводить к «Работам по монтажу дверей».
SERVICE_LEMMAS = {"работа", "услуга", "ремонт", "монтаж", "обслуживание", "установка",
                  "строительство", "сервис", "наладка", "аренда", "перевозка"}
SERVICE_PENALTY = 0.3


def _is_service(code: str) -> bool:
    return code[:2].isdigit() and int(code[:2]) >= 33


def _service_query(q: Normalized, terms: list[str]) -> bool:
    return bool(SERVICE_LEMMAS & (set(q.core) | set(terms)))


def siblings(data: Data, code: str) -> list[str]:
    """Соседние коды того же родителя (уровень родителя ≥ 5, не больше MAX_SIBLINGS):
    «Комплектующие пассажирских вагонов» → «… вагонов электропоездов», «… трамвайных вагонов»."""
    parent = data.codes[code].parent
    if not parent or data.codes[parent].level < 5:
        return []
    sib = [c for c in data.children.get(parent, []) if c != code]
    return sib if len(sib) <= MAX_SIBLINGS else []


# ---------------------------------------------------------------------------

def _idf(data: Data, term: str) -> float:
    n = len(data.codes)
    df = data.lemma_df.get(term, 0)
    if df == 0:
        reg = len(data.reg_index.get(term, ()))
        return 1.0 + math.log(1 + n / (1 + reg / 50)) if reg else 1.0
    return 1.0 + math.log(n / df)


def _correct(data: Data, term: str) -> str | None:
    """Исправление опечатки по словарю данных (только для длинных слов)."""
    if len(term) < 6:
        return None
    pool = [w for w in data.vocab if w[:1] == term[:1] and abs(len(w) - len(term)) <= 2]
    m = difflib.get_close_matches(term, pool, n=1, cutoff=0.86)
    return m[0] if m else None


def _ancestor_lemmas(data: Data, code: str) -> set[str]:
    s: set[str] = set()
    for p in data.parent_chain(code):
        s |= data.code_lemmas.get(p.code, frozenset())
    return s


def _resolve_terms(data: Data, q: Normalized, syns: list[Synonym]):
    corrections: dict[str, str] = {}
    unknown: list[str] = []
    terms: list[str] = []
    extra_ctx: list[str] = []
    syn_words = {w for s in syns for w in normalize(s.term).core}
    for t in q.core:
        if t in data.vocab:
            terms.append(t)
        elif t in syn_words:
            unknown.append(t)  # слово известно только из словаря — ищем по значению
        else:
            fix = _correct(data, t)
            ctx = None
            if not fix:  # опечатка в сложном слове: «гидроцилиндор» → «цилиндр» + «гидравлический»
                for pref, pctx in PREFIXES.items():
                    if t.startswith(pref) and len(t) - len(pref) >= 4:
                        rest = t[len(pref):]
                        fix = rest if rest in data.vocab else _correct(data, rest)
                        ctx = pctx if fix else None
                        break
            if fix:
                corrections[t] = fix
                terms.append(fix)
                if ctx:
                    extra_ctx.append(ctx)
            else:
                unknown.append(t)
    for s in syns:
        for t in normalize(s.meaning).core:
            if t not in terms:
                terms.append(t)
    context = [c for c in dict.fromkeys(q.context + extra_ctx) if c not in terms]
    return terms, context, corrections, unknown


def _search(data: Data, terms: list[str], context: list[str], tnved: str | None) -> dict[str, Candidate]:
    """Шаг 4: справочник, реестр и пары. Возвращает кандидатов с оценкой score."""
    cands: dict[str, Candidate] = {}

    def cand(code: str) -> Candidate:
        c = cands.get(code)
        if c is None:
            oc = data.codes[code]
            c = Candidate(code=code, name=oc.name, level=oc.level, is_leaf=data.is_leaf(code))
            cands[code] = c
        return c

    weights = {t: _idf(data, t) for t in terms}
    total_w = sum(weights.values()) or 1.0
    other_ctx = TECH_CONTEXTS - set(context) - set(terms) if context else set()

    # --- 4а: справочник ОКПД2 — леммы наименования и родителей
    lex_codes: set[str] = set()
    for t in terms:
        lex_codes |= data.code_index.get(t, set())
    for code in lex_codes:
        own = data.code_lemmas[code]
        anc = _ancestor_lemmas(data, code)
        own_w = sum(w for t, w in weights.items() if t in own)
        anc_w = sum(w for t, w in weights.items() if t not in own and t in anc)
        ctx = sum(1.0 if cx in own else 0.5 if cx in anc else 0.0 for cx in context)
        c = cand(code)
        c.own_coverage = own_w / total_w
        c.lex_coverage = (own_w + anc_w) / total_w
        extra = max(0, len(own) - len(terms) - len(context))
        c.lex_score = c.own_coverage + 0.5 * (c.lex_coverage - c.own_coverage) \
            + 0.3 * ctx + 0.1 / (1 + extra)
        if other_ctx & own and not set(context) & own:
            c.lex_score *= 0.5  # «гидро» в коде при «пневмо» во вводе
        c.sources.add("справочник")

    # --- 4б: реестр — голоса с весом «Записей в реестре»
    row_hits: Counter[int] = Counter()
    for t in terms:
        w = weights[t]
        for i in data.reg_index.get(t, ()):
            row_hits[i] += w
    min_cov = 0.999 if len(terms) <= 2 else 0.6
    votes: dict[str, list[tuple[float, int, str]]] = defaultdict(list)
    for i, hit_w in row_hits.items():
        cov = hit_w / total_w
        if cov < min_cov:
            continue
        if tnved and data.reg_tnved[i][:4] != tnved[:4]:
            continue
        code = data.reg_okpd[i]
        if code not in data.codes:
            continue  # агент не предлагает коды вне справочника
        lem = data.reg_lemmas[i]
        k = cov
        for cx in context:
            k *= 1.0 if cx in lem else 0.35
        if other_ctx & lem:
            k *= 0.3
        votes[code].append((k, data.reg_records[i], data.reg_name[i]))
    for code, vs in votes.items():
        c = cand(code)
        c.sources.add("реестр")
        c.reg_rows = len(vs)
        c.reg_records = sum(r for _, r, _ in vs)
        c.reg_weight = sum(k * r for k, r, _ in vs)
        c.reg_examples = [n for _, _, n in sorted(vs, key=lambda x: (-x[0], -x[1]))[:5]]
        if not c.is_leaf:
            c.notes.append("в реестре указан неконечный код — голос за всю ветку")

    # --- 4в: пары ОКПД2 ↔ ТН ВЭД (только при указанном ТН ВЭД)
    pair_bonus: dict[str, float] = defaultdict(float)
    if tnved:
        rank = {"точное": 3, "по началу": 2, "4 знака": 1}
        for p in data.pairs:
            if p.okpd not in data.codes:
                continue
            if p.tnved == tnved:
                kind, k = "точное", 1.0
            elif p.tnved.startswith(tnved) or tnved.startswith(p.tnved):
                kind, k = "по началу", 0.7
            elif p.tnved[:4] == tnved[:4]:
                kind, k = "4 знака", 0.3
            else:
                continue
            if kind == "4 знака" and p.okpd not in cands:
                continue  # по 4 знакам — только усиление уже найденных кодов
            c = cand(p.okpd)
            if rank[kind] > rank.get(c.pair_match, 0):
                c.pair_match = kind
            c.pair_records += p.records
            c.pair_tnved.append(p.tnved)
            c.sources.add("пары ТН ВЭД")
            pair_bonus[p.okpd] = max(pair_bonus[p.okpd], k)

    # --- итоговая оценка
    max_reg = max((c.reg_weight for c in cands.values()), default=0.0)
    for c in cands.values():
        reg = math.log1p(c.reg_weight) / math.log1p(max_reg) if max_reg > 0 else 0.0
        c.score = c.lex_score + 0.8 * reg + 0.6 * pair_bonus.get(c.code, 0.0)
        if c.sources == {"пары ТН ВЭД"}:
            c.score *= 0.5  # пара без совпадения слов — слабый сигнал
        if c.level <= 4:
            c.score *= 0.6  # слишком общие группировки
    return cands


def _expand_hierarchy(data: Data, cands: dict[str, Candidate], terms: list[str], context: list[str],
                      top_n: int) -> None:
    """Шаг 5: дочерние коды для неконечного кода, совпадающего с вводом; родитель лучших кодов."""
    def cand(code: str) -> Candidate:
        c = cands.get(code)
        if c is None:
            oc = data.codes[code]
            c = Candidate(code=code, name=oc.name, level=oc.level, is_leaf=data.is_leaf(code))
            cands[code] = c
        return c

    tset = set(terms)
    ranked = sorted(cands.values(), key=lambda c: -c.score)[:top_n]
    for parent in ranked:
        if parent.is_leaf or parent.level < 5 or parent.own_coverage < 0.999 or parent.lex_score <= 0:
            continue
        own = data.code_lemmas[parent.code]
        extra = len(own - tset - set(context))
        if context and (TECH_CONTEXTS - set(context) - tset) & own and not set(context) & own:
            continue  # «Гидроцилиндры» не раскрываем для «пневмоцилиндр»
        if extra > 3:
            continue  # наименование кода — не ввод, а широкое перечисление
        kids = list(data.children.get(parent.code, []))
        if parent.level == 5:  # вид → категории → подкатегории
            kids += [g for k in kids for g in data.children.get(k, [])]
        for code in kids[:15]:
            c = cand(code)
            if "дочерний" not in c.sources:
                c.sources.add("дочерний")
                c.notes.append(f"дочерний к {parent.code}")
            related = bool(tset & data.code_lemmas[code]) or data.code_lemmas[code] <= data.code_lemmas[parent.code] | {"прочий"}
            c.score = max(c.score, parent.score * (0.97 if related else 0.5))
    for c in sorted(cands.values(), key=lambda c: -c.score)[:6]:
        oc = data.codes[c.code]
        if c.is_leaf and oc.level == 7 and oc.parent in data.codes:
            p = cand(oc.parent)
            if not p.sources:
                p.sources.add("родитель")
                p.notes.append(f"родительская позиция для {c.code}")
            p.score = max(p.score, c.score * 0.6)


def retrieve(data: Data, description: str, tnved: str | None = None,
             synonyms_path: Path | None = None, max_candidates: int = 30,
             extra_queries: list[str] | None = None) -> Retrieval:
    """Поиск кандидатов. extra_queries — дополнительные формулировки (расширение запроса),
    результаты которых объединяются с основными."""
    t0 = time.perf_counter()
    tnved = clean_tnved(tnved)
    q = normalize(description)

    # шаг 3: синонимы
    syns = find_synonyms(description, synonyms_path) if synonyms_path else []
    terms, context, corrections, unknown = _resolve_terms(data, q, syns)

    cands = _search(data, terms, context, tnved) if terms else {}
    for s in syns:
        for code in s.codes:
            if code in data.codes:
                c = cands.get(code) or Candidate(code=code, name=data.name(code), level=data.codes[code].level,
                                                 is_leaf=data.is_leaf(code))
                cands[code] = c
                c.sources.add("словарь синонимов")
                c.notes.append(f"подтверждено в словаре синонимов: «{s.term}» = «{s.meaning}»")
                c.score += 2.0
    _expand_hierarchy(data, cands, terms, context, max_candidates)
    services_ok = _service_query(q, terms)
    if not services_ok:
        for c in cands.values():
            if _is_service(c.code):
                c.score *= SERVICE_PENALTY
    main = sorted(cands.values(), key=lambda c: (-c.score, c.code))

    # расширение запроса: лучшие коды по каждой формулировке
    extra: list[Candidate] = []
    extra_rank: dict[str, tuple[int, int]] = {}  # код → (место в своей формулировке, № формулировки)
    used = {c.code for c in main[:max_candidates]}
    top_score = main[0].score if main else 1.0
    for qi, eq in enumerate(extra_queries or []):
        eq_n = normalize(eq)
        eq_terms, eq_ctx, _, _ = _resolve_terms(data, eq_n, [])
        if not eq_terms:
            continue
        sub = _search(data, eq_terms, eq_ctx, tnved)
        _expand_hierarchy(data, sub, eq_terms, eq_ctx, 5)
        if not services_ok:
            for c in sub.values():
                if _is_service(c.code):
                    c.score *= SERVICE_PENALTY
        # формулировка должна совпасть большей частью слов: «части и принадлежности
        # для автобусов» не должна приводить к частям звукового оборудования
        # (кандидаты из реестра уже прошли порог совпадения с наименованиями реестра)
        good = [c for c in sub.values()
                if c.score > 0.3 and (c.lex_coverage >= 0.6 or "реестр" in c.sources)]
        rank = 0
        for c in sorted(good, key=lambda c: -c.score)[:4]:
            rank += 1
            c.sources.add("расширение запроса")
            c.notes.append(f"по формулировке «{eq}»")
            if c.code in cands:
                base = cands[c.code]
                base.sources |= c.sources
                base.notes.append(f"по формулировке «{eq}»")
                base.score = max(base.score, 0.8 * top_score * min(1.0, c.score))
                continue
            if c.code in used:
                continue
            c.score = 0.8 * top_score * min(1.0, c.score / 1.5)
            used.add(c.code)
            extra.append(c)
            extra_rank[c.code] = (rank, qi)
            cands[c.code] = c

    # отбор: основная выдача + зарезервированные места для расширения.
    # Места раздаются по очереди: лучший код каждой формулировки, затем второй и т. д.,
    # чтобы одна формулировка не вытесняла остальные (разные толкования ввода).
    n_extra = min(len(extra), max_candidates // 2)
    final = sorted(cands.values(), key=lambda c: (-c.score, c.code))
    extra_keep = {c.code for c in sorted(extra, key=lambda c: (extra_rank[c.code], -c.score))[:n_extra]}
    # разнообразие: не более 6 «соседей» по одному родителю (кроме раскрытых дочерних)
    per_parent: Counter[str] = Counter()
    main_keep: list[Candidate] = []
    for c in final:
        if c.code in extra_keep:
            continue
        parent = data.codes[c.code].parent
        if "дочерний" not in c.sources:
            if per_parent[parent] >= 6:
                continue
            per_parent[parent] += 1
        main_keep.append(c)
        if len(main_keep) >= max_candidates - len(extra_keep):
            break
    keep = sorted(main_keep + [cands[c] for c in extra_keep], key=lambda c: (-c.score, c.code))
    return Retrieval(
        description=description, tnved=tnved, query=q, terms=terms, corrections=corrections,
        unknown=unknown, synonyms=syns, candidates=keep, extra_queries=list(extra_queries or []),
        elapsed=time.perf_counter() - t0,
    )
