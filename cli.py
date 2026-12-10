"""Командная строка: python cli.py "описание" [--tnved 8412210000] [--md] [--retrieval-only]"""
from __future__ import annotations

import argparse
import sys

from okpd2_agent.agent import Agent
from okpd2_agent.data_loader import DataError
from okpd2_agent.ranking import ModelError
from okpd2_agent.retrieval import TnvedFormatError


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Подбор кодов ОКПД2 по описанию продукции")
    ap.add_argument("description", help="описание продукции")
    ap.add_argument("--tnved", help="код ТН ВЭД (4–10 цифр)")
    ap.add_argument("--md", action="store_true", help="вывод таблицы в Markdown")
    ap.add_argument("--retrieval-only", action="store_true", help="только поиск кандидатов, без модели")
    ap.add_argument("--model", help="модель (переопределяет settings.toml)")
    args = ap.parse_args(argv)

    try:
        agent = Agent()
        if args.model:
            from okpd2_agent.config import ALLOWED_MODELS
            if args.model not in ALLOWED_MODELS:
                ap.error(f"модель должна быть одной из: {', '.join(ALLOWED_MODELS)}")
            agent.settings.model = args.model
        if args.retrieval_only:
            r = agent.retrieve(args.description, args.tnved)
            print(f"Термины: {r.terms}; контекст: {r.query.context}; неизвестные: {r.unknown}; "
                  f"исправления: {r.corrections}; {r.elapsed:.2f} с")
            for c in r.candidates:
                print(f"{c.score:5.2f}  {c.code:14} {c.name}  [{', '.join(sorted(c.sources))}]"
                      + (f" реестр: {c.reg_records}" if c.reg_records else "")
                      + (f" пара: {c.pair_records}" if c.pair_match else ""))
            return 0
        res = agent.find(args.description, args.tnved)
    except TnvedFormatError as e:
        print(f"Ошибка формата ТН ВЭД: {e}", file=sys.stderr)
        return 2
    except (DataError, ModelError, ValueError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1

    print(res.to_markdown() if args.md else res.to_text())
    print(f"\nСценарий: {res.scenario}; время: {res.elapsed:.1f} с (поиск {res.retrieval_time:.2f} с)")
    if res.assumption and sys.stdin.isatty():
        ans = input("Да / Нет: ").strip().lower()
        if ans in ("да", "д", "yes", "y"):
            agent.confirm(res, True)
            print(f"Записано в словарь синонимов: «{res.assumption.term}» = «{res.assumption.meaning}»")
        elif ans in ("нет", "н", "no", "n"):
            agent.confirm(res, False)
            clar = input("Уточните, что означает слово: ").strip()
            if clar:
                res2 = agent.find(args.description, args.tnved, clarification=clar)
                print(res2.to_markdown() if args.md else res2.to_text())
                if res2.assumption and input("Да / Нет: ").strip().lower() in ("да", "д", "yes", "y"):
                    agent.confirm(res2, True)
                    print("Записано в словарь синонимов.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
