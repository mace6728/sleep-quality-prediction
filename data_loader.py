import os

import numpy as np
import pandas as pd

NON_FEATURES = ['date', 'sleep_quality', 'participant_id']


class DataLoader:
    """Reads processed_data.csv, the output of preprocessing.py."""

    def __init__(self, processed_file='processed_data.csv'):
        if not os.path.exists(processed_file):
            raise FileNotFoundError(f"{processed_file} not found. Run preprocessing.py first.")

        print(f"Loading data from {processed_file}...")
        df = pd.read_csv(processed_file, parse_dates=['date'])
        # The target is Fitbit's overall_score; keep the self-reported PMSYS
        # sleep_quality as an ordinary feature under another name.
        self.full_data = df.rename(columns={
            'sleep_quality': 'pmsys_sleep_quality',
            'overall_score': 'sleep_quality',
        })
        # Past sleep quality is also an input, always in column 0.
        self.feature_columns = ['sleep_quality'] + [
            c for c in self.full_data.columns if c not in NON_FEATURES]

    def participants(self):
        return sorted(self.full_data['participant_id'].unique())

    def load_participant_data(self, participant_id):
        df = self.full_data[self.full_data['participant_id'] == participant_id]
        return df.sort_values('date').reset_index(drop=True)


def make_windows(values, window_size):
    """Pairs each window of consecutive rows with column 0 of the row after it."""
    X = [values[i - window_size:i] for i in range(window_size, len(values))]
    y = [values[i, 0] for i in range(window_size, len(values))]
    return np.array(X), np.array(y)
