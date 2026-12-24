"""Runs the whole pipeline on made-up data shaped like PMData."""
import json

import numpy as np
import pandas as pd
import pytest

import preprocessing
import train
from data_loader import make_windows

DAYS = 12


@pytest.fixture
def pmdata(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    dates = pd.date_range('2020-01-01', periods=DAYS)
    for n, pid in enumerate(['p01', 'p02', 'p03']):
        fitbit = tmp_path / 'pmdata' / pid / 'fitbit'
        pmsys = tmp_path / 'pmdata' / pid / 'pmsys'
        fitbit.mkdir(parents=True)
        pmsys.mkdir()
        # p02 has no step readings until day 6.
        steps = [{'dateTime': str(d), 'value': str(1000 * (n + 1))}
                 for i, d in enumerate(dates) if not (pid == 'p02' and i < 5)]
        (fitbit / 'steps.json').write_text(json.dumps(steps))
        # Nobody has a sleep score on day 4.
        scored = dates.delete(3)
        pd.DataFrame({
            'timestamp': [f'{d.date()}T07:00:00Z' for d in scored],
            'sleep_log_entry_id': range(len(scored)),
            'overall_score': rng.integers(60, 95, len(scored)),
        }).to_csv(fitbit / 'sleep_score.csv', index=False)
        pd.DataFrame({
            'effective_time_frame': [f'{d.date()}T08:00:00Z' for d in dates],
            'mood': rng.integers(1, 6, DAYS),
            'sleep_quality': rng.integers(1, 6, DAYS),
        }).to_csv(pmsys / 'wellness.csv', index=False)
    (tmp_path / 'pmdata' / 'participant-overview.csv').write_text(
        ',,,\nParticipant ID,Age,Gender,Height\np01,30,male,180\np02,40,female,170\np03,50,male,175\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, 'EPOCHS', 2)
    return tmp_path


def test_preprocessing_does_not_mix_participants_or_invent_targets(pmdata):
    preprocessing.main()
    df = pd.read_csv('processed_data.csv', parse_dates=['date'])

    assert len(df) == 3 * (DAYS - 1)
    assert pd.Timestamp('2020-01-04') not in set(df['date'])
    # Scores keep their original scale.
    assert df['overall_score'].between(60, 95).all()
    # p02's missing early steps must not be filled with p01's 1000.
    assert set(df.loc[df['participant_id'] == 'p02', 'steps']) == {0, 2000}
    assert 'sleep_log_entry_id' not in df.columns
    assert {'Gender_male', 'Gender_female'} <= set(df.columns)


def test_training_reports_real_scores(pmdata):
    preprocessing.main()
    train.main()

    assert list(pd.read_csv('results.csv')['participant']) == ['p01', 'p02', 'p03']
    preds = pd.read_csv('detailed_predictions.csv', parse_dates=['date'])
    source = pd.read_csv('processed_data.csv', parse_dates=['date'])
    merged = preds.merge(source, on=['participant_id', 'date'], validate='one_to_one')
    assert len(merged) == len(preds) == 3 * (DAYS - 1 - train.WINDOW_SIZE)
    assert np.allclose(merged['actual_sleep_quality'], merged['overall_score'])


def test_window_target_is_the_next_row():
    X, y = make_windows(np.arange(10.0).reshape(5, 2), 3)
    assert X.shape == (2, 3, 2)
    assert list(y) == [6.0, 8.0]
