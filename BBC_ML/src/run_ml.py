import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from .config import Config
from .utils import set_seed, ensure_dir
from .dataio import load_dataset, make_or_load_splits, build_splits
from .clean import batch_clean
from .features import build_vectorizer
from .train_ml import train_all_models
from .evaluate import evaluate

def _to_confidence(
    y_score: Optional[np.ndarray],
    i: int,
    pred_label: int,
) -> Optional[float]:
    """
    Return "confidence" for this sample:
    - If predict_proba: use probability of predicted class (multi-class) or predicted label prob (binary).
    - If decision_function: use raw decision score (may be margin), still stored as float.
    """
    if y_score is None:
        return None

    y_score = np.asarray(y_score)

    # multi-class scores/probabilities: (n_samples, n_classes)
    if y_score.ndim == 2:
        # pick score/prob of predicted class
        return float(y_score[i, pred_label])

    # binary decision_function often: (n_samples,)
    if y_score.ndim == 1:
        return float(y_score[i])

    return None


def _save_error_repo(
    *,
    out_path: Path,
    texts: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray],
) -> None:
    """
    Save misclassified samples.
    Each record includes: text, predict, truth, confidence
    (I also include idx for traceability; if you insist on only 4 fields, tell me and I'll remove it.)
    """
    records: List[Dict[str, Any]] = []

    for i, (txt, yt, yp) in enumerate(zip(texts, y_true, y_pred)):
        if int(yt) == int(yp):
            continue

        conf = _to_confidence(y_score, i, int(yp))

        records.append(
            {
                "idx": int(i),
                "text": txt,
                "predict": int(yp),
                "truth": int(yt),
                "confidence": conf,
            }
        )

    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ErrorRepo] saved {len(records)} errors -> {out_path}")


def main():
    cfg = Config()
    ensure_dir(cfg.reports_dir)
    ensure_dir(cfg.splits_dir)
    set_seed(cfg.seed)

    # ✅ 确保 error_repo 目录存在（只改 run_ml.py，不动 config.py 也能工作）
    error_dir = Path(getattr(cfg, "error_dir", cfg.result_dir / "error_repo"))
    ensure_dir(error_dir)

    df = load_dataset(str(cfg.dataset_csv))
    train_idx, test_idx = make_or_load_splits(
        df, cfg.splits_dir, seed=cfg.seed, test_size=cfg.test_size
    )
    splits = build_splits(df, train_idx, test_idx)

    # 用于训练/预测的清洗文本
    X_train = batch_clean(splits.X_train)
    X_test = batch_clean(splits.X_test)

    # ✅ 错误记录里建议放“原始文本”（未清洗），更贴近原句
    raw_test_texts = list(splits.X_test)

    for feat in ["bow", "tfidf"]:
        feat_dir = cfg.reports_dir / feat
        ensure_dir(feat_dir)

        vectorizer = build_vectorizer(feat)
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        models = train_all_models(X_train_vec, splits.y_train, seed=cfg.seed)

        for name, model in models.items():
            y_pred = model.predict(X_test_vec)

            y_score = None
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test_vec)
            elif hasattr(model, "decision_function"):
                y_score = model.decision_function(X_test_vec)

            metrics = evaluate(splits.y_test, y_pred, y_score=y_score)

            # metrics json（你原来的逻辑）
            out = feat_dir / f"{name}_metrics.json"
            out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            print(f"[{feat}] {name}: {metrics}")

            # ✅ 关键：写 error_repo_{bowsvm}.json 这种（共 8 个）
            model_tag = f"{feat}{str(name).lower()}"  # bow + svm -> bowsvm
            err_path = error_dir / f"error_repo_{model_tag}.json"

            _save_error_repo(
                out_path=err_path,
                texts=raw_test_texts,
                y_true=np.asarray(splits.y_test),
                y_pred=np.asarray(y_pred),
                y_score=None if y_score is None else np.asarray(y_score),
            )

    print("\nDone. Metrics saved to result/reports/{bow,tfidf}/")
    print("Done. Error repos saved to result/error_repo/ (8 json files)")


if __name__ == "__main__":
    main()