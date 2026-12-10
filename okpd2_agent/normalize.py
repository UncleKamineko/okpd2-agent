"""Нормализация текста (раздел 4, шаги 1–2 ТЗ).

- нижний регистр, «ё» → «е»;
- удаление слов с цифрами (модели, артикулы, размеры, номера ТУ);
- лемматизация pymorphy3;
- отделение технических приставок: «пневмодроссель» → «дроссель» + контекст «пневматический».
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import pymorphy3

_morph = pymorphy3.MorphAnalyzer()

# Приставка → лемма-контекст. Приставка сама по себе совпадения не даёт.
PREFIXES: dict[str, str] = {
    "пневмо": "пневматический",
    "гидро": "гидравлический",
    "электро": "электрический",
    "термо": "термический",
    "вибро": "вибрационный",
    "авто": "автомобильный",
    "мото": "мотоциклетный",
    "радио": "радиотехнический",
    "фото": "фотографический",
    "аэро": "аэродинамический",
}
# Слова, которые начинаются с приставки, но не являются сложными
_NO_SPLIT = {
    "автомат", "автоматика", "автоматический", "автоматизированный", "автомобиль",
    "автомобильный", "автобус", "автономный", "автор", "электрон", "электронный",
    "электрод", "электрика", "электрический", "гидрат", "термос", "термин",
    "фотон", "радиус", "мотор", "моторный", "мотоцикл", "мотоциклетный",
    "гидравлика", "пневматика", "термометр",
}

# Части речи, которые не несут смысла для поиска
_STOP_POS = {"PREP", "CONJ", "PRCL", "INTJ", "NPRO", "PRED", "NUMR"}
_STOP_WORDS = {
    "для", "и", "или", "с", "со", "из", "на", "в", "во", "по", "от", "к", "ко", "без",
    "под", "при", "до", "не", "а", "но", "же", "то", "тип", "типа", "вид", "прочий",
    "шт", "мм", "см", "м", "кг", "г", "л", "ту", "гост", "ост", "тд", "тп", "др",
    "набор", "комплект", "изделие",
}

_WORD_RE = re.compile(r"[0-9a-zа-я]+(?:-[0-9a-zа-я]+)*")
_HAS_DIGIT = re.compile(r"\d")


@dataclass(frozen=True)
class Term:
    lemma: str
    context: bool = False  # True — контекст от приставки


@dataclass
class Normalized:
    text: str
    core: list[str] = field(default_factory=list)     # основные леммы (по порядку, без повторов)
    context: list[str] = field(default_factory=list)  # контекст от приставок

    @property
    def all_terms(self) -> set[str]:
        return set(self.core) | set(self.context)


def prepare(text: str) -> str:
    text = (text or "").lower().replace("ё", "е")
    return text


def _canon(lemma: str) -> str:
    """Унификация вариантов написания лемм."""
    lemma = lemma.replace("ё", "е")
    # «двухсторонний» = «двусторонний», «двухходовой» = «двуходовой»
    if lemma.startswith("двух") and len(lemma) > 6:
        lemma = "дву" + lemma[4:]
    elif lemma.startswith("трех") and len(lemma) > 6:
        lemma = "тре" + lemma[4:]
    return lemma


@lru_cache(maxsize=500_000)
def _parse(word: str) -> tuple[str, str | None]:
    p = _morph.parse(word)[0]
    return p.normal_form, p.tag.POS


@lru_cache(maxsize=500_000)
def lemma_terms(word: str) -> tuple[Term, ...]:
    """Леммы одного слова (без цифр) с учётом приставок."""
    if not word or word in _STOP_WORDS:
        return ()
    if len(word) == 1 or word in PREFIXES:
        return ()  # приставка сама по себе не даёт совпадения
    lemma, pos = _parse(word)
    if pos in _STOP_POS or lemma in _STOP_WORDS:
        return ()
    lemma = _canon(lemma)
    if lemma in _NO_SPLIT:
        return (Term(lemma),)
    for pref, ctx in PREFIXES.items():
        if lemma.startswith(pref) and len(lemma) - len(pref) >= 4:
            rest = lemma[len(pref):]
            if rest.startswith("-"):
                rest = rest[1:]
            rest_lemma, _ = _parse(rest)
            rest_lemma = _canon(rest_lemma)
            if _morph.word_is_known(rest) or _morph.word_is_known(rest_lemma):
                return (Term(rest_lemma), Term(ctx, context=True))
    return (Term(lemma),)


def tokenize(text: str) -> list[str]:
    """Слова без цифр; составные через дефис разбиваются."""
    words: list[str] = []
    for m in _WORD_RE.finditer(prepare(text)):
        tok = m.group(0)
        if _HAS_DIGIT.search(tok):
            continue
        parts = tok.split("-")
        # «пневмо-дроссель» → «пневмодроссель»
        if len(parts) == 2 and parts[0] in PREFIXES:
            words.append(parts[0] + parts[1])
            continue
        words.extend(p for p in parts if p)
    return words


def normalize(text: str) -> Normalized:
    res = Normalized(text=text)
    seen_core: set[str] = set()
    seen_ctx: set[str] = set()
    for w in tokenize(text):
        for t in lemma_terms(w):
            if t.context:
                if t.lemma not in seen_ctx:
                    seen_ctx.add(t.lemma)
                    res.context.append(t.lemma)
            elif t.lemma not in seen_core:
                seen_core.add(t.lemma)
                res.core.append(t.lemma)
    # контекстное прилагательное, введённое явно, — основной термин; дубль в контексте не нужен
    res.context = [c for c in res.context if c not in seen_core]
    return res


def lemma_set(text: str) -> frozenset[str]:
    """Все леммы текста (основа + контекст) — для индексирования наименований."""
    n = normalize(text)
    return frozenset(n.core) | frozenset(n.context)
