import pytest

from okpd2_agent.retrieval import retrieve
from okpd2_agent.synonyms import find_synonyms, read_synonyms, save_synonym


def test_save_and_update(tmp_path, data):
    p = tmp_path / "synonyms.csv"
    save_synonym(p, "Куплунг", "быстроразъёмное соединение", ["24.44.26.130", "24.20.40.000"], data.codes)
    save_synonym(p, "куплунг", "быстроразъёмное соединение", ["24.44.26.130", "22.21.29.130"], data.codes)
    syns = read_synonyms(p)
    assert list(syns) == ["куплунг"]
    assert syns["куплунг"].codes == ["24.44.26.130", "22.21.29.130"]
    raw = p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert "Термин;Значение;Коды ОКПД2;Дата" in raw.decode("utf-8-sig")


def test_invalid_code_rejected(tmp_path, data):
    with pytest.raises(ValueError):
        save_synonym(tmp_path / "s.csv", "x", "y", ["99.99.99.999"], data.codes)


def test_synonym_used_in_retrieval(tmp_path, data, settings):
    p = tmp_path / "synonyms.csv"
    save_synonym(p, "куплунг", "быстроразъёмное соединение", ["24.44.26.130", "24.20.40.000"], data.codes)
    assert find_synonyms("Куплунг", p)
    r = retrieve(data, "куплунг", None, p, settings.max_candidates)
    assert not r.all_unknown
    c = [x.code for x in r.candidates]
    assert "24.44.26.130" in c and "24.20.40.000" in c
