"""Точка входа: find_okpd2(description, tnved) -> Result."""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field

from . import journal
from .config import Settings, load_settings
from .data_loader import Data, load_data
from .normalize import prepare
from .ranking import ModelAnswer, interpret, rank
from .render import ResultRow, build_rows, confirmation_text, to_markdown, to_text
from .retrieval import Retrieval, clean_tnved, retrieve
from .synonyms import save_synonym

log = logging.getLogger(__name__)


@dataclass
class Assumption:
    term: str      # слово/фраза как ввёл пользователь (нижний регистр)
    meaning: str   # предложенное толкование
    codes: list[str]

    @property
    def text(self) -> str:
        return confirmation_text(self.term, self.meaning)


@dataclass
class Result:
    request_id: str
    description: str
    tnved: str | None
    scenario: str                  # А | Б | В | Г+Б | Г+В
    remark: str
    rows: list[ResultRow]
    assumption: Assumption | None = None
    candidates: list[str] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    retrieval_time: float = 0.0
    elapsed: float = 0.0
    model: str = ""

    @property
    def codes(self) -> list[str]:
        return [r.code for r in self.rows]

    def to_markdown(self) -> str:
        return to_markdown(self.rows, self.remark, self.assumption.text if self.assumption else "")

    def to_text(self) -> str:
        return to_text(self.rows, self.remark, self.assumption.text if self.assumption else "")


class Agent:
    """Держит загруженные данные и настройки; данные грузятся один раз."""

    def __init__(self, settings: Settings | None = None, data: Data | None = None):
        self.settings = settings or load_settings()
        self.data = data or load_data(self.settings.data_dir, self.settings.cache_dir)

    def retrieve(self, description: str, tnved: str | None = None,
                 extra_queries: list[str] | None = None) -> Retrieval:
        return retrieve(self.data, description, tnved, self.settings.synonyms_path,
                        self.settings.max_candidates, extra_queries)

    def find(self, description: str, tnved: str | None = None, clarification: str | None = None) -> Result:
        """Подбор кодов. clarification — уточнение пользователя после ответа «Нет»."""
        t0 = time.perf_counter()
        description = (description or "").strip()
        if not description:
            raise ValueError("Описание продукции не заполнено")
        tnved = clean_tnved(tnved)
        rid = uuid.uuid4().hex[:12]
        r0 = self.retrieve(description, tnved)
        assumption_meaning: str | None = None
        queries: list[str] = []
        base = description
        if clarification and clarification.strip():
            # повторный подбор по уточнению пользователя после ответа «Нет»
            assumption_meaning = base = clarification.strip()
            if self.settings.query_expansion:
                _, queries = interpret(self.settings, base, tnved)
        elif r0.all_unknown:
            # шаг 7: режим предположения
            assumption_meaning, queries = interpret(self.settings, description, tnved, r0.unknown)
            base = assumption_meaning
        elif self.settings.query_expansion:
            _, queries = interpret(self.settings, description, tnved)
        if base == description and not queries:
            r = r0
        else:
            r = self.retrieve(base, tnved, queries)
            r.description = description
            if assumption_meaning:
                r.unknown = r0.unknown or r.unknown
        ans: ModelAnswer = rank(self.data, r, self.settings, assumption_meaning)
        rows = build_rows(self.data, ans)
        scenario = ans.scenario
        assumption = None
        if assumption_meaning:
            scenario = f"Г+{ans.scenario if ans.scenario != 'А' else 'Б'}"
            term = " ".join(prepare(description).split())
            assumption = Assumption(term, assumption_meaning,
                                    [x.code for x in rows if x.grade != "Не подходит"])
        res = Result(
            request_id=rid, description=description, tnved=tnved, scenario=scenario,
            remark=ans.remark, rows=rows, assumption=assumption,
            candidates=[c.code for c in r.candidates], dropped=ans.dropped,
            retrieval_time=r.elapsed, elapsed=time.perf_counter() - t0, model=self.settings.model,
        )
        journal.write(self.settings.log_path, {
            "type": "request", "id": rid, "description": description, "tnved": tnved,
            "clarification": clarification, "model": self.settings.model, "queries": queries,
            "candidates": [{"code": c.code, "score": round(c.score, 3), "sources": sorted(c.sources)}
                           for c in r.candidates],
            "answer": ans.raw, "dropped": ans.dropped, "scenario": scenario,
            "assumption": assumption.__dict__ if assumption else None,
            "retrieval_time": round(r.elapsed, 3), "elapsed": round(res.elapsed, 3),
        })
        return res

    def confirm(self, result: Result, yes: bool) -> None:
        """Ответ пользователя на блок подтверждения. «Да» — запись в synonyms.csv."""
        if not result.assumption:
            raise ValueError("В ответе нет предположения для подтверждения")
        a = result.assumption
        if yes:
            save_synonym(self.settings.synonyms_path, a.term, a.meaning, a.codes, self.data.codes)
        journal.write(self.settings.log_path, {
            "type": "confirmation", "id": result.request_id, "term": a.term,
            "meaning": a.meaning, "codes": a.codes, "confirmed": yes,
        })


_default_agent: Agent | None = None


def get_agent() -> Agent:
    global _default_agent
    if _default_agent is None:
        _default_agent = Agent()
    return _default_agent


def find_okpd2(description: str, tnved: str | None = None) -> Result:
    return get_agent().find(description, tnved)
