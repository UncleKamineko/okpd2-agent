from okpd2_agent.config import load_settings


def test_railway_volume_keeps_runtime_files_separate_from_source_data(monkeypatch, tmp_path):
    monkeypatch.delenv("RAILWAY_VOLUME_MOUNT_PATH", raising=False)
    local = load_settings()
    assert local.synonyms_path == local.data_dir / "synonyms.csv"

    monkeypatch.setenv("RAILWAY_VOLUME_MOUNT_PATH", str(tmp_path))
    railway = load_settings()
    assert railway.data_dir == local.data_dir
    assert railway.model == local.model
    assert railway.synonyms_path == tmp_path / "synonyms.csv"
    assert railway.log_path == tmp_path / "logs" / "requests.jsonl"
    assert railway.cache_dir == tmp_path / "cache"
