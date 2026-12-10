import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from okpd2_agent.config import load_settings  # noqa: E402
from okpd2_agent.data_loader import load_data  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "api: приёмочные тесты с вызовом Anthropic API")


def pytest_collection_modifyitems(config, items):
    from okpd2_agent.config import api_key
    if api_key():
        return
    skip = pytest.mark.skip(reason="не задан ключ API (ANTHROPIC_API_KEY или OKPD2_ANTHROPIC_KEY)")
    for item in items:
        if "api" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def data(settings):
    return load_data(settings.data_dir, settings.cache_dir)
