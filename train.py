import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset

from data_loader import DataLoader, make_windows
from feedback import FeedbackSystem
from model import PerSQ

# Configuration
WINDOW_SIZE = 3
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
HIDDEN_UNITS = [50, 30, 20]
DROPOUT_RATE = 0.2
SEED = 42


def train_model(train_loader, input_size):
    model = PerSQ(input_size, HIDDEN_UNITS, DROPOUT_RATE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for _ in range(EPOCHS):
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch.unsqueeze(1))
            loss.backward()
            optimizer.step()

    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X)).view(-1).numpy()


def run_fold(participant_data, test_p, feature_cols):
    """Trains on everyone except test_p. Returns (actual, predicted) in score units."""
    train_values = {p: df[feature_cols].to_numpy(dtype=float)
                    for p, df in participant_data.items() if p != test_p}

    # Fit on the training participants only.
    scaler = MinMaxScaler().fit(np.concatenate(list(train_values.values())))

    # Window each participant separately so no window spans two people.
    windows = [make_windows(scaler.transform(v), WINDOW_SIZE) for v in train_values.values()]
    X_train = np.concatenate([X for X, _ in windows])
    y_train = np.concatenate([y for _, y in windows])

    test_values = participant_data[test_p][feature_cols].to_numpy(dtype=float)
    X_test, _ = make_windows(scaler.transform(test_values), WINDOW_SIZE)
    actuals = test_values[WINDOW_SIZE:, 0]

    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    train_loader = TorchDataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = train_model(train_loader, X_train.shape[2])

    # Undo the scaling of column 0 (the target).
    preds = predict(model, X_test) * scaler.data_range_[0] + scaler.data_min_[0]
    return actuals, preds


def main():
    torch.manual_seed(SEED)

    dl = DataLoader()
    participant_data = {}
    for p in dl.participants():
        df = dl.load_participant_data(p)
        # Two test points at least: R2 is undefined for one.
        if len(df) >= WINDOW_SIZE + 2:
            participant_data[p] = df
        else:
            print(f"Skipping {p} (insufficient data)")

    if len(participant_data) < 2:
        print("Leave-one-out needs at least two participants with enough data.")
        return

    # Patterns are mined from everyone. They only produce the advice text and
    # play no part in the predictions or the metrics.
    feedback_sys = FeedbackSystem()
    feedback_cols = [c for c in dl.feature_columns if c not in ('sleep_quality', 'pmsys_sleep_quality')]
    feedback_sys.fit(pd.concat(participant_data.values(), ignore_index=True), feedback_cols)

    print(f"Starting LOOCV on {len(participant_data)} participants...")
    results = []
    all_predictions = []

    for test_p, test_df in participant_data.items():
        print(f"Testing on {test_p}...")
        actuals, preds = run_fold(participant_data, test_p, dl.feature_columns)

        mse = mean_squared_error(actuals, preds)
        result = {
            'participant': test_p,
            'MAE': mean_absolute_error(actuals, preds),
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'R2': r2_score(actuals, preds),
        }
        results.append(result)
        print(f"  MAE: {result['MAE']:.4f}, RMSE: {result['RMSE']:.4f}, R2: {result['R2']:.4f}")

        predicted_rows = test_df.iloc[WINDOW_SIZE:]
        for (_, row), actual, pred in zip(predicted_rows.iterrows(), actuals, preds):
            all_predictions.append({
                'participant_id': test_p,
                'date': row['date'],
                'actual_sleep_quality': actual,
                'predicted_sleep_quality': pred,
                'feedback': feedback_sys.generate_feedback(row, pred),
            })

    df_results = pd.DataFrame(results)
    print("\nOverall Results:")
    print(df_results.mean(numeric_only=True))
    df_results.to_csv('results.csv', index=False)
    print("Results saved to results.csv")

    pd.DataFrame(all_predictions).to_csv('detailed_predictions.csv', index=False)
    print("Detailed predictions saved to detailed_predictions.csv")


if __name__ == "__main__":
    main()
