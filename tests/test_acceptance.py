"""Приёмочные тесты по разделу 8 ТЗ. Вызывают Anthropic API (маркер api)."""
import dataclasses
import re

import pytest

from okpd2_agent.agent import Agent

pytestmark = pytest.mark.api

LOW_GRADES = {"Возможный", "Запасной", "Не подходит", ""}


@pytest.fixture(scope="module")
def agent(settings, data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("acc")
    # отдельные журнал и словарь: тесты не меняют рабочий data/synonyms.csv
    s = dataclasses.replace(settings, log_path=tmp / "log.jsonl", data_dir=tmp, state_dir=None)
    return Agent(s, data)


@pytest.fixture
def isolated_agent(settings, data, tmp_path):
    """Агент со своим пустым synonyms.csv; справочники уже загружены."""
    s = dataclasses.replace(settings, log_path=tmp_path / "log.jsonl", data_dir=tmp_path, state_dir=None)
    return Agent(s, data)


def grades(res):
    return {r.code: r.grade for r in res.rows}


def check_common(data, res, expected, traps=()):
    g = grades(res)
    for code in expected:
        assert code in g, f"нет ожидаемого кода {code}: {g}"
    for code, grade in g.items():
        assert code in data.codes
        if code not in expected and not any(re.fullmatch(t.replace(".", r"\.").replace("*", ".*"), code) for t in traps):
            assert grade in LOW_GRADES, f"лишний код {code} с оценкой {grade}"
    for row in res.rows:
        assert row.name == data.name(row.code)
        if not data.is_leaf(row.code):
            assert row.comment.startswith("Неконечный код, дочерние: ")
    for t in traps:
        for code, grade in g.items():
            if re.fullmatch(t.replace(".", r"\.").replace("*", ".*"), code):
                assert grade == "Не подходит", f"ловушка {code} с оценкой {grade}"


def test_1_hydrocylinder_with_tnved(agent, data):
    res = agent.find("Гидроцилиндр двустороннего действия для экскаватора", "8412210000")
    assert res.scenario == "Б"
    g = grades(res)
    check_common(data, res, ["28.12.11.111", "28.12.11.112", "28.12.11.110"], ["28.12.11.113", "28.12.11.115"])
    assert g["28.12.11.111"] == "Предпочтительный"
    pref = [r for r in res.rows if r.grade == "Предпочтительный"][0]
    assert re.search(r"\d+\s+запис", pref.comment), "нет числа записей реестра по паре"


def test_1b_hydrocylinder_without_tnved(agent, data):
    res = agent.find("Гидроцилиндр двустороннего действия для экскаватора")
    check_common(data, res, ["28.12.11.111", "28.12.11.112", "28.12.11.110"])
    assert grades(res)["28.12.11.111"] == "Предпочтительный"


def test_2_pneumothrottle(agent, data):
    res = agent.find("пневмодроссель")
    assert res.scenario == "Б"
    check_common(data, res, ["28.12.14.120", "28.12.14.190"], ["27.11.50.130", "27.33.13.164"])
    assert grades(res)["28.12.14.120"] == "Предпочтительный"
    assert res.remark


def test_3_pneumocylinder(agent, data):
    res = agent.find("пневмоцилиндр")
    assert res.scenario == "Б"
    check_common(data, res, ["28.12.11.120", "28.12.11.121", "28.12.11.122", "28.12.11.123",
                             "28.12.11.124", "28.12.11.129"])


def test_4_check_valve(agent, data):
    res = agent.find("клапан обратный")
    assert res.scenario == "Б"
    check_common(data, res, ["28.14.11.131", "28.12.14.120", "28.12.14.110", "28.14.11.130"], ["28.14.13.110"])
    g = grades(res)
    assert g["28.14.11.131"] == "Предпочтительный"


def test_5_kuplung_and_confirmation(isolated_agent, data):
    a = isolated_agent
    res = a.find("куплунг")
    assert res.scenario == "Г+В"
    assert res.assumption is not None
    assert "зависит" in res.remark.lower()
    check_common(data, res, ["24.44.26.130", "24.20.40.000", "22.21.29.130", "28.12.14.120"])
    assert all(r.grade in ("", "Не подходит") for r in res.rows)
    a.confirm(res, True)
    assert a.settings.synonyms_path.exists()
    res2 = a.find("куплунг")
    assert res2.assumption is None


def test_6_fitting(agent, data):
    res = agent.find("фитинг")
    assert res.scenario == "В"
    assert "зависит" in res.remark.lower()
    check_common(data, res, ["24.44.26.130", "24.20.40.000", "22.21.29.130", "24.52.30.000", "24.51.30.000"])
    assert all(r.grade in ("", "Не подходит") for r in res.rows)
    assert any(re.search(r"\d+\s+запис", r.comment) for r in res.rows)


def test_7_door_drive(agent, data):
    res = agent.find("привод открывания дверей")
    assert res.scenario == "В"
    assert "зависит" in res.remark.lower()
    check_common(data, res, ["29.32.30.239", "28.22.19.169", "30.20.40.141", "30.20.40.142",
                             "30.20.40.130", "30.20.40.120", "28.99.39.190", "25.72.14.120"],
                 ["28.14.20.*", "29.32.30.233"])
    by = {r.code: r for r in res.rows}
    assert "низкая уверенность" in by["28.99.39.190"].comment.lower()
