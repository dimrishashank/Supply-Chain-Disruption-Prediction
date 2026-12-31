"""Independent checks on the public panel and saved evaluation. No model files are loaded."""
import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
import sqlite3
from statistics import median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check_rows(records):
    if not records:
        raise ValueError('Empty dataset')
    errors = Counter()
    good, keys = [], set()
    for r in records:
        if not {'resource', 'date', 'risk_label'} <= r.keys():
            raise ValueError('Need resource, date and risk_label columns')
        if any(v is None or not isinstance(v, str) or v.strip().lower() in {'', 'nan', 'null'} for v in r.values()):
            errors['missing or malformed'] += 1
            continue
        item = r['resource'].strip()
        try:
            day = date.fromisoformat(r['date'].strip()[:10])
            label = float(r['risk_label'])
            if label not in (0, 1):
                raise ValueError
        except ValueError:
            errors['invalid date or binary label'] += 1
            continue
        key = (item, day.isoformat())
        if key in keys:
            errors['duplicate item/week'] += 1
            continue
        keys.add(key)
        good.append((*key, int(label)))
    print(f'{len(records)} rows, {sum(errors.values())} flagged ({sum(errors.values())/len(records):.2%})', dict(errors))
    return good


def assess(rows, report):
    items = Counter(x[0] for x in rows)
    weeks = sorted({x[1] for x in rows})
    if len(items) != 4 or len(rows) != 4*len(weeks) or len(weeks) < 5:
        raise ValueError('Expected a complete panel for four resources')
    if any((date.fromisoformat(b)-date.fromisoformat(a)).days != 7 for a,b in zip(weeks, weeks[1:])):
        raise ValueError('Week spacing is inconsistent')
    boundary = weeks[int(len(weeks)*0.8)]
    test = [r for r in rows if r[1] >= boundary]
    overlap = sum(day < boundary and date.fromisoformat(day)+timedelta(weeks=4) >= date.fromisoformat(boundary)
                  for _,day,_ in rows)
    print('Rows per resource:', dict(items))
    print('Reference chronological split:',len(rows)-len(test),'train,',len(test),'test, first test week',boundary)
    print('Training rows whose four-week horizon reaches the test period:', overlap)
    print('Review their label source dates before claiming a gap between training and test.')
    if not report or len({m['model'] for m in report}) != len(report):
        raise ValueError('Missing or duplicate model results')
    auc = {m['model']:float(m['roc_auc']) for m in report}
    if not all(isfinite(v) and 0 <= v <= 1 for v in auc.values()):
        raise ValueError('Invalid ROC-AUC')
    x = auc['XGBoost']
    for model in ['LightGBM','FT-Transformer']:
        base = auc[model]
        relative = f'{(x/base-1):+.2%}' if base else 'undefined'
        print(f'XGBoost {x:.4f} vs {model} {base:.4f}: {x-base:+.4f} AUC, {relative} relative')
    result = next(r for r in report if r['model']=='XGBoost')
    if 'precision' in result and 'recall' in result:
        precision, recall = float(result['precision']), float(result['recall'])
        positives = sum(r[2] for r in test)
        tp = round(positives*recall)
        if 0 < precision <= 1 and 0 < recall <= 1 and tp > 0:
            alerts = round(tp/precision)
            if (alerts > 0 and alerts-tp <= len(test)-positives and
                    abs(tp/alerts-precision) <= .000051 and abs(tp/positives-recall) <= .000051):
                print(f'Counts consistent with reported rounding: {tp}/{alerts} correct alerts, '
                      f'{tp}/{positives} positive cases detected. Verify with saved predictions.')
            else:
                print('No matching counts under this split. Check labels and predictions.')


def benchmark(rows, repetitions):
    """New local test, using a controlled schema rather than historical timings."""
    if repetitions < 10:
        raise ValueError('Use at least 10 paired repetitions')
    keys = sorted((item,day) for item,day,_ in rows)
    params = [keys[i*len(keys)//32] for i in range(32)]
    query = ('SELECT k.item, k.week, r.risk FROM lookup_keys k '
             'CROSS JOIN observations r ON r.item=k.item AND r.week=k.week ORDER BY k.rowid')
    dbs = []
    try:
        for indexed in [False, True]:
            db = sqlite3.connect(':memory:')
            dbs.append(db)
            db.execute('PRAGMA automatic_index=OFF')
            db.execute('CREATE TABLE observations(item TEXT,week TEXT,risk INTEGER)')
            db.execute('CREATE TABLE lookup_keys(item TEXT,week TEXT)')
            db.executemany('INSERT INTO observations VALUES (?,?,?)',rows)
            db.executemany('INSERT INTO lookup_keys VALUES (?,?)',params)
            if indexed:
                db.execute('CREATE INDEX item_week ON observations(item,week)')
            db.commit()
            print('Indexed' if indexed else 'Scan', [r[-1] for r in db.execute('EXPLAIN QUERY PLAN '+query)])
        expected = dbs[0].execute(query).fetchall()
        if len(expected)!=32:
            raise ValueError('Unexpected JOIN cardinality')
        timings = [[],[]]
        for trial in range(repetitions+10):
            for i in (trial%2,1-trial%2):
                start = perf_counter_ns()
                result = dbs[i].execute(query).fetchall()
                duration = perf_counter_ns()-start
                if result != expected:
                    raise ValueError('Query results differ')
                if trial >= 10:
                    timings[i].append(duration/1e6)
        old,new = map(median,timings)
        print(f'SQLite {sqlite3.sqlite_version}, {repetitions} paired runs, scan {old:.6f} ms, '
              f'indexed {new:.6f} ms, median reduction {(1-new/old):.2%}. Local microbenchmark only.')
    finally:
        for db in dbs:
            db.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sql', type=int, metavar='PAIRS', help='Optional in-memory SQLite JOIN experiment')
    p.add_argument('--quality-only', type=Path, metavar='CSV', help='Count invalid rows in a compatible file')
    args = p.parse_args()
    try:
        records = load(args.quality_only or ROOT/'data/processed/labeled_dataset.csv')
        rows = check_rows(records)
        if len(rows) != len(records):
            p.error('Flagged rows found. No model or timing results reported.')
        if not args.quality_only:
            assess(rows, load(ROOT/'outputs/evaluation_report.csv'))
            if args.sql is not None:
                benchmark(rows,args.sql)
    except (KeyError,ValueError,OSError,sqlite3.Error) as exc:
        p.error(str(exc))
