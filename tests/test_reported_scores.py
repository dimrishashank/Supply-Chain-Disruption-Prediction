"""Recompute headline test statistics using the project's existing model API."""
from pathlib import Path
import csv
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def checked_metrics(labels, scores, threshold=0.55):
    truth = [float(v) for v in labels]
    predictions = [float(v) for v in scores]
    if not truth or len(truth) != len(predictions) or set(truth) != {0, 1}:
        raise ValueError("Use aligned positive and negative test observations")
    if not all(math.isfinite(s) and 0 <= s <= 1 for s in predictions):
        raise ValueError("Expected probabilities in [0,1]")
    pos = [p for t,p in zip(truth,predictions) if t]
    neg = [p for t,p in zip(truth,predictions) if not t]
    tp = sum(p >= threshold for p in pos)
    fp = sum(p >= threshold for p in neg)
    # Pair comparisons are cheap at this test size and handle equal scores.
    auc = sum((p>n) + 0.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
    return {'tp':tp, 'fp':fp, 'fn':len(pos)-tp, 'tn':len(neg)-fp,
            'precision':tp/(tp+fp) if tp+fp else 0.0, 'recall':tp/len(pos), 'roc_auc':auc}


def test_saved_forecast_results():
    from src.models.trainer import ModelTrainer
    from src.models.xgboost_model import XGBoostModel
    trainer = ModelTrainer()
    x_train, x_test, _, y_test = trainer.prepare_data()
    assert (len(x_train),len(x_test)) == (1044,264), "Update the documented split if the panel changed"
    assert len(trainer.feature_names) == 18
    assert trainer.train_df['date'].max() < trainer.test_df['date'].min()
    model = XGBoostModel.load()
    assert trainer.feature_names == model.feature_names
    scores = model.predict_proba(x_test)
    metrics = checked_metrics(y_test,scores)
    with (ROOT / 'outputs/evaluation_report.csv').open(encoding='utf-8-sig',newline='') as f:
        report = {row['model']:row for row in csv.DictReader(f)}
    for field in ('precision','recall','roc_auc'):
        assert math.isclose(metrics[field], float(report['XGBoost'][field]), abs_tol=0.000051), (field,metrics)
    assert tuple(metrics[k] for k in ('tp','fp','fn','tn')) == (41,2,49,172), metrics
    for other,expected in [('FT-Transformer',0.2261),('LightGBM',0.0158)]:
        gap = metrics['roc_auc'] - float(report[other]['roc_auc'])
        assert abs(gap-expected)<0.00011, (other,gap)
