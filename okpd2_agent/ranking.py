"""Ранжирование кандидатов моделью Claude (раздел 4, шаги 6–7 ТЗ)."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from .config import NO_KEY_MESSAGE, Settings, api_key
from .data_loader import Data
from .retrieval import Retrieval

log = logging.getLogger(__name__)

PROMPTS = Path(__file__).parent / "prompts"

GRADES = ("Предпочтительный", "Вероятный", "Возможный", "Запасной", "Не подходит")
SCENARIOS = ("А", "Б", "В")

RANKING_SCHEMA = {
    "type": "object",
    "properties": {
        "scenario": {"type": "string", "enum": list(SCENARIOS)},
        "remark": {"type": "string"},
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "grade": {"type": "string", "enum": [*GRADES, ""]},
                    "code": {"type": "string"},
                    "comment": {"type": "string"},
                },
                "required": ["grade", "code", "comment"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scenario", "remark", "rows"],
    "additionalProperties": False,
}

INTERPRET_SCHEMA = {
    "type": "object",
    "properties": {
        "interpretation": {"type": "string"},
        "queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["interpretation", "queries"],
    "additionalProperties": False,
}


class ModelError(RuntimeError):
    """Модель недоступна или ответила некорректно."""


@dataclass
class ModelRow:
    grade: str
    code: str
    comment: str


@dataclass
class ModelAnswer:
    scenario: str
    remark: str
    rows: list[ModelRow]
    dropped: list[dict] = field(default_factory=list)   # отброшенные строки с причиной
    raw: dict = field(default_factory=dict)


def _client() -> anthropic.Anthropic:
    key = api_key()
    if not key:
        raise ModelError(NO_KEY_MESSAGE)
    return anthropic.Anthropic(api_key=key)


def _call(settings: Settings, system: str, user: str, schema: dict, max_tokens: int = 16000,
          effort: str | None = None) -> dict:
    client = _client()
    kwargs = dict(
        model=settings.model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort or settings.effort,
                       "format": {"type": "json_schema", "schema": schema}},
    )
    try:
        if settings.fallbacks and settings.model != "claude-haiku-5-5":
            # серверный резерв при отказе модели (refusal)
            resp = client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = client.messages.create(**kwargs)
    except anthropic.AuthenticationError as e:
        raise ModelError("Ключ API отклонён: ключ неверен или отозван.") from e
    except anthropic.NotFoundError as e:
        raise ModelError(f"Модель {settings.model} недоступна для этого ключа.") from e
    except anthropic.RateLimitError as e:
        raise ModelError("Превышен лимит запросов к API, повторите позже.") from e
    except anthropic.APIStatusError as e:
        raise ModelError(f"Модель не ответила: ошибка API {e.status_code}.") from e
    except anthropic.APIConnectionError as e:
        raise ModelError("Модель не ответила: нет соединения с API.") from e

    if resp.stop_reason == "refusal":
        raise ModelError("Модель отказалась отвечать на запрос.")
    if resp.stop_reason == "max_tokens":
        raise ModelError("Ответ модели обрезан по лимиту токенов.")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ModelError("Модель вернула некорректный JSON.") from e


def interpret(settings: Settings, description: str, tnved: str | None,
              unknown: list[str] | None = None) -> tuple[str, list[str]]:
    """Расширение запроса и (если есть незнакомые слова) толкование — шаги 4 и 7.

    Возвращает (толкование или "", формулировки для поиска)."""
    system = (PROMPTS / "interpret.md").read_text(encoding="utf-8")
    payload: dict = {"description": description}
    if tnved:
        payload["tnved"] = tnved
    if unknown:
        payload["unknown_words"] = unknown
    out = _call(settings, system, json.dumps(payload, ensure_ascii=False), INTERPRET_SCHEMA,
                max_tokens=8000, effort="low")
    meaning = (out.get("interpretation") or "").strip()
    queries = [q.strip() for q in out.get("queries") or [] if q and q.strip()][:10]
    if unknown and not meaning:
        raise ModelError("Модель не предложила толкование незнакомого слова.")
    return meaning, queries


def build_user_message(data: Data, r: Retrieval, assumption: str | None = None) -> str:
    payload = {
        "description": r.description,
        "tnved": r.tnved or "не указан",
        "search_terms": r.terms,
        "candidates": [c.to_prompt(data) for c in r.candidates],
    }
    if r.corrections:
        payload["typo_corrections"] = r.corrections
    if r.synonyms:
        payload["synonyms"] = [{"term": s.term, "meaning": s.meaning} for s in r.synonyms]
    if assumption:
        payload["assumption"] = (f"Слов {', '.join(r.unknown) or r.description!r} нет в справочных данных; "
                                 f"кандидаты подобраны в предположении, что это «{assumption}».")
    return json.dumps(payload, ensure_ascii=False, indent=1)


def validate(data: Data, r: Retrieval, out: dict) -> ModelAnswer:
    """Проверка после модели (раздел 7): коды, оценки, порядок."""
    scenario = out.get("scenario")
    if scenario not in SCENARIOS:
        raise ModelError(f"Модель вернула недопустимый сценарий: {scenario!r}")
    # допустимы кандидаты, дочерние коды неконечных и соседи конечных (поля children, siblings)
    allowed = r.allowed_codes(data)
    rows: list[ModelRow] = []
    dropped: list[dict] = []
    seen: set[str] = set()
    for row in out.get("rows") or []:
        code = (row.get("code") or "").strip()
        grade = (row.get("grade") or "").strip()
        if grade and grade not in GRADES:
            raise ModelError(f"Модель вернула оценку вне набора: {grade!r}")
        if code not in data.codes:
            dropped.append({"code": code, "reason": "нет в okpd2.csv"})
            log.warning("Отброшен код %s: нет в okpd2.csv", code)
            continue
        if code not in allowed:
            dropped.append({"code": code, "reason": "нет среди кандидатов"})
            log.warning("Отброшен код %s: нет среди кандидатов", code)
            continue
        if code in seen:
            continue
        seen.add(code)
        rows.append(ModelRow(grade, code, (row.get("comment") or "").strip()))

    # сценарий В — колонка «Оценка» пустая (кроме ловушек)
    if scenario == "В":
        for x in rows:
            if x.grade and x.grade != "Не подходит":
                x.grade = ""
    else:
        for x in rows:
            if not x.grade:
                x.grade = "Возможный"
    # не более одного «Предпочтительного»
    pref = [x for x in rows if x.grade == "Предпочтительный"]
    for x in pref[1:]:
        x.grade = "Вероятный"
    # порядок: по оценкам, внутри — как у модели; ловушки в конце, не более 3
    order = {g: i for i, g in enumerate(("", *GRADES[:-1]))} if scenario == "В" else \
        {g: i for i, g in enumerate(GRADES)}
    order["Не подходит"] = 99
    rows = sorted(rows, key=lambda x: order.get(x.grade, 50))  # sorted() устойчива
    traps = [x for x in rows if x.grade == "Не подходит"]
    if len(traps) > 3:
        for x in traps[3:]:
            dropped.append({"code": x.code, "reason": "ловушек больше 3"})
        rows = [x for x in rows if x.grade != "Не подходит"] + traps[:3]
    if not [x for x in rows if x.grade != "Не подходит"]:
        raise ModelError("Модель не выбрала ни одного кода.")
    remark = (out.get("remark") or "").strip()
    return ModelAnswer(scenario=scenario, remark=remark, rows=rows, dropped=dropped, raw=out)


def rank(data: Data, r: Retrieval, settings: Settings, assumption: str | None = None) -> ModelAnswer:
    if not r.candidates:
        raise ModelError("Не найдено ни одного кандидата для ранжирования.")
    system = (PROMPTS / "ranking.md").read_text(encoding="utf-8")
    out = _call(settings, system, build_user_message(data, r, assumption), RANKING_SCHEMA)
    return validate(data, r, out)
