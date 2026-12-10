def test_counts(data):
    assert len(data.codes) == 21165
    assert data.leaf_count == 13980
    assert len(data.codes) - data.leaf_count == 7185


def test_codes_are_strings(data):
    assert "08.11" in data.codes
    assert data.codes["08.11"].level == 3
    assert all(p.tnved.isdigit() for p in data.pairs[:100])


def test_children_of_pneumocylinders(data):
    assert data.children["28.12.11.120"] == [
        "28.12.11.121", "28.12.11.122", "28.12.11.123", "28.12.11.124", "28.12.11.129"]
    assert not data.is_leaf("28.12.11.120")
    assert data.is_leaf("28.12.11.121")


def test_parent_chain(data):
    chain = [p.code for p in data.parent_chain("28.12.11.121")]
    assert chain == ["28.12.11.120", "28.12.11", "28.12.1", "28.12", "28.1", "28"]


def test_trap_branch(data):
    # «Приводы» 28.14.20.* лежат в «Детали и узлы арматуры»
    chain = [p.code for p in data.parent_chain("28.14.20.112")]
    assert "28.14.2" in chain
