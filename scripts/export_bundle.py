"""
Обучить baseline-модель и выгрузить бандл для сервиса (artifacts/).

Локально, на синтетике (реальных данных локально нет — только проверка всего пути):
    python scripts/export_bundle.py --synthetic
На реальных данных (каталог с train_transaction.csv / train_identity.csv):
    python scripts/export_bundle.py --data-dir data/ieee-fraud-detection
Из бандла, обученного в Kaggle (ноутбук 02_bundle, `kaggle_run.py output 02_bundle`):
    python scripts/export_bundle.py --from-kaggle
    -> копия в artifacts/, конвертация model.txt -> model.onnx и сверка скоров сервиса со скорами Kaggle
    Калибратор и пороги (calibrator.json, thresholds.json) берутся из бандла, а если их там нет
    (бандл собран до недели 3) — из вывода ноутбука 05_decision (reports/kaggle/05_decision/reports).
    Сервис проверит, что они посчитаны для этой же модели (model_version).
Последний шаг всех режимов — model_card.json (паспорт бандла, без него сервис не стартует).
Только пересобрать карточку готового бандла (например, после замены calibrator.json):
    python scripts/export_bundle.py --card
Эталон мониторинга (S2, S3) в готовый бандл: вывод ноутбука 09_reference + скоры val_cal из
выгрузки ML1 -> artifacts/reference_stats.json, затем карточка пересобирается:
    python scripts/export_bundle.py --reference
Для бандлов, собранных до 15.11, окно данных и версии библиотек Kaggle берутся из
reports/kaggle (env_kaggle.txt ноутбука 02_bundle и логи split_by_time).
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudscore.artifacts import BUNDLE_FILES, DECISION_FILES, attach_onnx, export_bundle, load_spec  # noqa: E402
from fraudscore.baseline import prepare_dataset  # noqa: E402
from fraudscore.config import FEATURE_SETS, PRODUCT_FEATURE_SET  # noqa: E402
from fraudscore.model_card import read_env_file, window_from_logs, write_model_card  # noqa: E402
from fraudscore.synthetic import write_raw_csv  # noqa: E402


KAGGLE_BUNDLE = ROOT / "reports/kaggle/02_bundle/artifacts"
FEATURE_REFERENCE = ROOT / "reports/kaggle/09_reference/artifacts/feature_reference.json"
POLICY_INPUTS = ROOT / "reports/kaggle/06_month/month/policy_inputs.parquet"


def attach_reference(bundle: str, feature_ref_path: str, policy_inputs: str) -> None:
    """Эталон мониторинга в готовый бандл. Скоры val_cal сверяются с квантилями скора из spec:
    так проверяется, что выгрузка ML1 посчитана той же моделью, что лежит в бандле."""
    import json

    import numpy as np
    import pandas as pd

    from fraudscore.monitoring import build_reference, save_reference

    with open(feature_ref_path, encoding="utf-8") as f:
        feature_ref = json.load(f)
    inputs = pd.read_parquet(policy_inputs, columns=["split", "score"])
    scores = inputs.loc[inputs["split"] == "val_cal", "score"].to_numpy(float)
    spec = load_spec(bundle)
    q = spec.get("score_quantiles_val_cal")
    if q is not None:
        diff = float(np.max(np.abs(np.quantile(scores, np.linspace(0, 1, len(q))) - np.asarray(q))))
        if diff > 1e-6:
            raise SystemExit(f"Скоры val_cal из {policy_inputs} не от модели бандла: квантили расходятся на {diff:.1e}")
    ref = build_reference(bundle, feature_ref, scores)
    path = save_reference(bundle, ref)
    print(f"[INFO] {path}: {ref['model_version']}, главные признаки: "
          + ", ".join(t["name"] for t in ref["top_features"][:8]) + ", …")


def kaggle_fallback(kaggle_bundle: Path) -> dict:
    """Окно данных и среда обучения для бандла, в spec которого их нет (собран до карточки)."""
    spec = load_spec(str(kaggle_bundle))
    if spec["data_source"] != "ieee-cis" or (spec.get("data_window") and spec.get("training_env")):
        return {}
    return {
        "training_env": read_env_file(str(kaggle_bundle.parent / "reports" / "env_kaggle.txt")),
        "data_window": window_from_logs(sorted(str(p) for p in (ROOT / "reports/kaggle").glob("*/*.log"))),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="синтетика со схемой IEEE-CIS")
    src.add_argument("--data-dir", help="каталог с CSV соревнования")
    src.add_argument("--from-kaggle", nargs="?", const=str(KAGGLE_BUNDLE),
                     help="каталог бандла из Kaggle (по умолчанию reports/kaggle/02_bundle/artifacts)")
    src.add_argument("--card", action="store_true", help="только пересобрать model_card.json бандла в --out")
    src.add_argument("--reference", nargs="?", const=str(FEATURE_REFERENCE),
                     help="эталон мониторинга из вывода 09_reference в бандл --out, затем карточка")
    ap.add_argument("--policy-inputs", default=str(POLICY_INPUTS),
                    help="выгрузка ML1 со скорами модели бандла на val_cal (для --reference)")
    ap.add_argument("--n", type=int, default=20_000, help="размер синтетики")
    ap.add_argument("--out", default=str(ROOT / "artifacts"))
    ap.add_argument("--feature-set", default=PRODUCT_FEATURE_SET, choices=sorted(FEATURE_SETS))
    args = ap.parse_args()

    if args.from_kaggle:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        for name in BUNDLE_FILES:
            shutil.copy2(Path(args.from_kaggle) / name, Path(args.out) / name)
        for name in DECISION_FILES:
            for src_dir in (Path(args.from_kaggle), ROOT / "reports/kaggle/05_decision/reports"):
                if (src_dir / name).exists():
                    shutil.copy2(src_dir / name, Path(args.out) / name)
                    print(f"[INFO] {name} <- {src_dir}")
                    break
            else:
                print(f"[WARN] {name} не найден: сервис будет работать на порогах-квантилях из spec")
        attach_onnx(args.out)
        write_model_card(args.out, kaggle_fallback(Path(args.from_kaggle)))
        return 0
    if args.reference:
        attach_reference(args.out, args.reference, args.policy_inputs)
        args.card = True
    if args.card:
        own = load_spec(args.out)   # бандл со своим окном данных (собран после 15.11) запасной путь не нужен
        fb = {} if own.get("data_window") and own.get("training_env") else kaggle_fallback(KAGGLE_BUNDLE)
        write_model_card(args.out, fb)
        return 0
    if args.synthetic:
        data_dir = write_raw_csv(tempfile.mkdtemp(prefix="ieee_synth_"), n=args.n)
        params, source = {"n_estimators": 300, "num_leaves": 31, "min_child_samples": 50}, "synthetic"
    else:
        data_dir, params, source = args.data_dir, None, "ieee-cis"
    df = prepare_dataset(data_dir)
    export_bundle(df, args.out, args.feature_set, lgbm_params=params, data_source=source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
