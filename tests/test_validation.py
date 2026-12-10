"""Проверка ответа модели и сборка таблицы — без вызова API."""
import pytest

from okpd2_agent.ranking import ModelError, validate
from okpd2_agent.render import build_rows
from okpd2_agent.retrieval import retrieve


@pytest.fixture(scope="module")
def r(data, settings):
    return retrieve(data, "пневмоцилиндр", None, None, settings.max_candidates)


def test_drops_unknown_and_foreign_codes(data, r):
    out = {"scenario": "Б", "remark": "", "rows": [
        {"grade": "Предпочтительный", "code": "28.12.11.121", "comment": "a"},
        {"grade": "Возможный", "code": "99.99.99.999", "comment": "нет в справочнике"},
        {"grade": "Возможный", "code": "01.11.11.111", "comment": "не кандидат"},
    ]}
    ans = validate(data, r, out)
    assert [x.code for x in ans.rows] == ["28.12.11.121"]
    assert {d["reason"] for d in ans.dropped} == {"нет в okpd2.csv", "нет среди кандидатов"}


def test_bad_grade_is_error(data, r):
    with pytest.raises(ModelError):
        validate(data, r, {"scenario": "Б", "remark": "", "rows": [
            {"grade": "Отличный", "code": "28.12.11.121", "comment": ""}]})


def test_order_single_preferred_traps_last(data, r):
    ans = validate(data, r, {"scenario": "Б", "remark": "", "rows": [
        {"grade": "Не подходит", "code": "28.12.11.110", "comment": "гидро"},
        {"grade": "Запасной", "code": "28.12.11.129", "comment": ""},
        {"grade": "Предпочтительный", "code": "28.12.11.121", "comment": ""},
        {"grade": "Предпочтительный", "code": "28.12.11.122", "comment": ""},
    ]})
    assert [x.grade for x in ans.rows] == ["Предпочтительный", "Вероятный", "Запасной", "Не подходит"]


def test_scenario_v_empty_grades(data, r):
    ans = validate(data, r, {"scenario": "В", "remark": "Код зависит от конструкции.", "rows": [
        {"grade": "Возможный", "code": "28.12.11.121", "comment": "если поршневой"},
        {"grade": "", "code": "28.12.11.123", "comment": "если плунжерный"},
    ]})
    assert all(x.grade == "" for x in ans.rows)


def test_names_from_okpd_and_nonleaf_mark(data, r):
    ans = validate(data, r, {"scenario": "Б", "remark": "", "rows": [
        {"grade": "Запасной", "code": "28.12.11.120", "comment": "Общая категория."},
        {"grade": "Предпочтительный", "code": "28.12.11.121", "comment": "x"},
    ]})
    rows = build_rows(data, ans)
    by = {x.code: x for x in rows}
    assert by["28.12.11.121"].name == data.name("28.12.11.121")
    assert by["28.12.11.120"].comment.startswith(
        "Неконечный код, дочерние: 28.12.11.121, 28.12.11.122, 28.12.11.123, 28.12.11.124, 28.12.11.129.")
