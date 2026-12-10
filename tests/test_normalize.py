from okpd2_agent.normalize import normalize


def test_lowercase_and_yo():
    assert normalize("ЁЛКА").core == ["елка"]


def test_digits_removed():
    n = normalize("Гидроцилиндр ГЦ-80.40х250 ТУ 4144-001-2020 Ду50 1200мм")
    assert "цилиндр" in n.core
    assert not any(any(ch.isdigit() for ch in t) for t in n.core)


def test_two_sided_variants_match():
    assert normalize("двустороннего").core == normalize("двухстороннего").core


def test_plural_singular():
    assert normalize("клапаны").core == normalize("клапан").core == ["клапан"]


def test_prefix_split():
    n = normalize("пневмодроссель")
    assert n.core == ["дроссель"]
    assert n.context == ["пневматический"]


def test_prefix_split_hydro_cylinder_plural():
    n = normalize("Гидроцилиндры")
    assert n.core == ["цилиндр"]
    assert n.context == ["гидравлический"]


def test_prefix_alone_does_not_match():
    assert normalize("пневмо").core == []
    assert normalize("пневмо").context == []


def test_no_split_for_ordinary_words():
    assert normalize("автомобиль").core == ["автомобиль"]
    assert normalize("автоматический").context == []


def test_stop_words_removed():
    n = normalize("привод для открывания дверей")
    assert "для" not in n.core
    assert n.core == ["привод", "открывание", "дверь"]
