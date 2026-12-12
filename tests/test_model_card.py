"""model_card.json: паспорт бандла и отказ сервиса стартовать с несогласованным бандлом."""

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxmltools")

from fraudscore.artifacts import ONNX_FILE, RULES_FILE, SPEC_FILE, load_spec  # noqa: E402
from fraudscore.decision import CALIBRATOR_FILE, THRESHOLDS_FILE  # noqa: E402
from fraudscore.model_card import (  # noqa: E402
    CARD_FILE, GUARDED_FILES, read_env_file, window_from_logs, write_model_card,
)
from fraudscore.serving import Scorer  # noqa: E402


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _edit(path: Path, fn) -> None:
    d = _read(path)
    fn(d)
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def _copy(bundle, tmp_path) -> Path:
    d = tmp_path / "bundle"
    shutil.copytree(bundle, d)
    return d


def test_card_describes_bundle(bundle, dataset):
    card, spec = _read(Path(bundle) / CARD_FILE), load_spec(bundle)
    assert card["model_version"] == spec["model_version"]
    assert set(card["files"]) == set(GUARDED_FILES)
    assert card["features"]["n"] == len(spec["features"])

    window = card["data_window"]
    assert window["source"] == "export_bundle"
    assert sum(s["rows"] for s in window["splits"].values()) == len(dataset)
    assert [s["days"][0] for s in window["splits"].values()] == [0, 120, 135, 150]
    assert window["splits"]["test"]["role"] == "только итоговая оценка"

    assert card["model"]["params"]["num_leaves"] == 15          # из model.txt, а не из кода
    assert card["env"]["training"]["lightgbm"] and card["env"]["export"]["onnxruntime"]
    assert card["metrics"]["test"] == spec["metrics_test"]
    assert card["checks"]["onnx_vs_training_max_abs_diff"] < 1e-4

    dl = Scorer(bundle).decision
    assert card["decision_layer"]["calibrator"] == dl.calib_info["method"]
    assert card["decision_layer"]["thresholds_score"]["control"] == dl.thr_info["t_control"]
    assert card["limitations"] and card["intended_use"]


def test_copied_bundle_starts(bundle, tmp_path):
    """Карточка не привязана к пути: бандл, скопированный целиком (том Docker), стартует."""
    scorer = Scorer(str(_copy(bundle, tmp_path)))
    assert scorer.card["model_version"] == scorer.model_version
    assert scorer.env_mismatch == []


TAMPER = {
    "нет карточки": (lambda d: (d / CARD_FILE).unlink(), "нет model_card.json"),
    "пороги изменены": (lambda d: _edit(d / THRESHOLDS_FILE, lambda t: t.update(t_control=t["t_control"] * 0.9)),
                        "thresholds.json: содержимое изменилось"),
    "подменён ONNX": (lambda d: (d / ONNX_FILE).write_bytes((d / ONNX_FILE).read_bytes() + b"\0"),
                      "model.onnx: содержимое изменилось"),
    "порядок признаков": (lambda d: _edit(d / SPEC_FILE, lambda s: s["features"].reverse()),
                          "порядок признаков"),
    "карточка другой модели": (lambda d: _edit(d / CARD_FILE, lambda c: c.update(model_version="lgbm-другая")),
                               "карточка для lgbm-другая"),
    "слой решений добавлен после карточки": (lambda d: _edit(d / CARD_FILE, lambda c: c["files"].pop(CALIBRATOR_FILE)),
                                            "calibrator.json: файл появился"),
    "нет файла": (lambda d: (d / RULES_FILE).unlink(), "rules_v2.json: файла нет"),
}


@pytest.mark.parametrize("case", list(TAMPER))
def test_service_refuses_inconsistent_bundle(bundle, tmp_path, case):
    tamper, reason = TAMPER[case]
    d = _copy(bundle, tmp_path)
    tamper(d)
    with pytest.raises(ValueError, match="не согласован") as err:
        Scorer(str(d))
    assert reason in str(err.value)


def test_api_does_not_start_with_inconsistent_bundle(bundle, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    d = _copy(bundle, tmp_path)
    _edit(d / THRESHOLDS_FILE, lambda t: t.update(t_deny=0.5))
    monkeypatch.setenv("FRAUDSCORE_ARTIFACTS", str(d))
    monkeypatch.setenv("FRAUDSCORE_JOURNAL", str(tmp_path / "journal.sqlite"))
    from service.main import app

    with pytest.raises(ValueError, match="не согласован"):
        with TestClient(app):
            pass


def test_rebuilt_card_for_old_bundle_uses_fallback(bundle, tmp_path):
    """Бандл, собранный до карточки (в spec нет окна данных и среды обучения)."""
    d = _copy(bundle, tmp_path)
    _edit(d / SPEC_FILE, lambda s: (s.pop("data_window"), s.pop("training_env")))
    with pytest.raises(ValueError, match="feature_spec.json: содержимое изменилось"):
        Scorer(str(d))

    env = {"python": "3.13.18", "lightgbm": "4.6.0"}
    card = write_model_card(str(d), fallback={"training_env": env})
    assert card["env"]["training"] == env
    assert card["data_window"]["source"].startswith("config")
    assert card["data_window"]["splits"]["test"]["days"] == [150, None]
    assert Scorer(str(d)).card["card_created_utc"] == card["card_created_utc"]


def test_env_mismatch_is_reported_not_fatal(bundle, tmp_path):
    d = _copy(bundle, tmp_path)
    _edit(d / CARD_FILE, lambda c: c["env"]["export"].update(onnxruntime="0.0.1"))
    scorer = Scorer(str(d))
    assert [m["lib"] for m in scorer.env_mismatch] == ["onnxruntime"]
    assert scorer.env_mismatch[0]["bundle"] == "0.0.1"


def test_window_and_env_from_kaggle_outputs(tmp_path):
    splits = ["train   : 410,601 | фрод 3.51% | с сессией 26.6%",
              "val_es  :  45,770 | фрод 3.63% | с сессией 17.7%",
              "val_cal :  39,533 | фрод 3.29% | с сессией 17.8%",
              "test    :  94,636 | фрод 3.47% | с сессией 20.9%"]
    # формат логов Kaggle: JSON-строки с текстом вывода
    log = "\n".join(json.dumps({"stream_name": "stdout", "data": f"  {s}\n"}, ensure_ascii=False) for s in splits)
    a, b, empty = tmp_path / "a.log", tmp_path / "b.log", tmp_path / "c.log"
    a.write_text(log, encoding="utf-8")
    b.write_text(log + "\n" + log, encoding="utf-8")
    empty.write_text("ничего про разбиение", encoding="utf-8")

    w = window_from_logs([a, b, empty])
    assert w["splits"]["train"]["rows"] == 410_601 and w["splits"]["val_cal"]["fraud_rate"] == 0.0329
    assert w["splits"]["test"]["identity_share"] == 0.209

    other = tmp_path / "other.log"
    other.write_text(log.replace("410,601", "410,600"), encoding="utf-8")
    assert window_from_logs([a, other]) is None          # логи расходятся — не угадываем

    env = tmp_path / "env_kaggle.txt"
    env.write_text("python==3.13.18\nlightgbm==4.6.0\n", encoding="utf-8")
    assert read_env_file(str(env)) == {"python": "3.13.18", "lightgbm": "4.6.0"}
    assert read_env_file(str(tmp_path / "нет.txt")) is None
