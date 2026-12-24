import json
import os
from pathlib import Path

import pytest

@pytest.fixture(scope="session")
def tasks_dir():
    return Path(os.environ.get("CH_TASKS", "~/data/harvey-labs/tasks/firm-knowledge/tasks")).expanduser()


@pytest.fixture(scope="session")
def task001(tasks_dir):
    return json.loads((tasks_dir / "001" / "task.json").read_text())


@pytest.fixture()
def mini_ws(tmp_path):
    m = tmp_path / "matters" / "1003-00001" / "Antitrust"
    m.mkdir(parents=True)
    (m / "second-request-strategy-memo.md").write_text(
        "# second-request-strategy-memo.docx\nmatter: 1003-00001\n\nThe FTC issued a Second Request.\n"
        + "\n".join(f"line {i}" for i in range(1000)))
    (tmp_path / "matters" / "1038-00001").mkdir(parents=True)
    return tmp_path
