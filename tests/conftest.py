import pytest

from backend import main
from backend.history import History


@pytest.fixture(autouse=True)
def isolate_history(monkeypatch,tmp_path):
    monkeypatch.setattr(main,'store',History(tmp_path/'history.sqlite3'))
