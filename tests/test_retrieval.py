import pytest

from okpd2_agent.retrieval import TnvedFormatError, clean_tnved, retrieve


def codes(data, settings, desc, tnved=None, extra=None):
    r = retrieve(data, desc, tnved, None, settings.max_candidates, extra)
    return r, [c.code for c in r.candidates]


@pytest.mark.parametrize("raw,exp", [("8412 21 000 0", "8412210000"), ("8412", "8412"), ("", None), (None, None)])
def test_clean_tnved(raw, exp):
    assert clean_tnved(raw) == exp


@pytest.mark.parametrize("raw", ["841", "84122100001", "abc"])
def test_clean_tnved_errors(raw):
    with pytest.raises(TnvedFormatError):
        clean_tnved(raw)


def test_speed(data, settings):
    r, _ = codes(data, settings, "привод открывания дверей", extra=["комплектующие лифтов прочие"] * 5)
    assert r.elapsed < 2.0


def test_limit(data, settings):
    _, c = codes(data, settings, "клапан")
    assert len(c) <= settings.max_candidates


def test_hydrocylinder_with_tnved(data, settings):
    r, c = codes(data, settings, "Гидроцилиндр двустороннего действия для экскаватора", "8412210000")
    for code in ["28.12.11.111", "28.12.11.112", "28.12.11.110", "28.12.11.113", "28.12.11.115"]:
        assert code in c
    assert r.candidate("28.12.11.111").pair_match in ("точное", "по началу")
    assert r.candidate("28.12.11.111").pair_records > 0


def test_hydrocylinder_without_tnved(data, settings):
    _, c = codes(data, settings, "Гидроцилиндр двустороннего действия для экскаватора")
    for code in ["28.12.11.111", "28.12.11.112", "28.12.11.110"]:
        assert code in c


def test_pneumocylinder_all_six(data, settings):
    r, c = codes(data, settings, "пневмоцилиндр")
    for code in ["28.12.11.120", "28.12.11.121", "28.12.11.122", "28.12.11.123", "28.12.11.124", "28.12.11.129"]:
        assert code in c
    # пневмо- выше гидро-
    assert c.index("28.12.11.120") < c.index("28.12.11.110") if "28.12.11.110" in c else True


def test_check_valve(data, settings):
    _, c = codes(data, settings, "клапан обратный")
    for code in ["28.14.11.131", "28.14.11.130", "28.12.14.110", "28.14.13.110"]:
        assert code in c


def test_check_valve_with_expansion(data, settings):
    _, c = codes(data, settings, "клапан обратный", extra=["пневмоклапаны", "гидроклапаны"])
    assert "28.12.14.120" in c


def test_fitting(data, settings):
    _, c = codes(data, settings, "фитинг")
    for code in ["24.44.26.130", "24.20.40.000", "22.21.29.130", "24.52.30.000", "24.51.30.000"]:
        assert code in c


def test_pneumothrottle(data, settings):
    r, c = codes(data, settings, "пневмодроссель", extra=["пневмоклапаны", "пневмоаппараты прочие"])
    assert r.terms == ["дроссель"]
    for code in ["28.12.14.120", "28.12.14.190", "27.33.13.164"]:
        assert code in c


def test_door_drive_with_expansion(data, settings):
    _, c = codes(data, settings, "привод открывания дверей", extra=[
        "комплектующие лифтов прочие", "узлы и детали кабин кузовов",
        "комплектующие железнодорожных пассажирских вагонов", "фурнитура для дверей"])
    for code in ["29.32.30.239", "28.22.19.169", "30.20.40.141", "25.72.14.120", "29.32.30.233"]:
        assert code in c
    assert any(x.startswith("28.14.20.") for x in c)  # ловушка тоже передаётся модели


def test_unknown_word(data, settings):
    r, c = codes(data, settings, "куплунг")
    assert r.all_unknown
    assert c == []


def test_typo_correction(data, settings):
    r, _ = codes(data, settings, "гидроцилиндор")
    assert "цилиндр" in r.terms


def test_codes_only_from_okpd(data, settings):
    for desc in ["фитинг", "клапан обратный", "дроссель"]:
        _, c = codes(data, settings, desc)
        assert all(x in data.codes for x in c)
