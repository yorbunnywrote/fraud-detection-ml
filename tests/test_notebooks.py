"""Ноутбуки запускаются только в Kaggle, поэтому синтаксис ячеек проверяем здесь, до отправки."""

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_compile(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        assert "id" in cell, f"{path.name}: у ячейки {i} нет id"
        if cell["cell_type"] != "code":
            continue
        # магии IPython (!pip, %time) Python не компилирует — пропускаем такие строки
        src = "".join(line for line in cell["source"] if not line.lstrip().startswith(("!", "%")))
        compile(src, f"{path.name}[{i}]", "exec")
