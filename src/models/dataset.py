"""
Loads the processed train/val/test CSVs and turns them into tensors the
model can consume. Categorical vocabularies and numeric normalization
statistics are fit on TRAIN ONLY and then applied to val/test -- fitting
them on the full dataset would leak information across the entity-based
split we already went to the trouble of enforcing at generation time.
"""

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .feature_list import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ACTION_LABELS


class Preprocessor:
    """Fit once on train data, then apply identically to train/val/test."""

    def __init__(self):
        self.numeric_mean = {}
        self.numeric_std = {}
        self.cat_vocab = {}  # feature -> {value: index}, index 0 reserved for unknown

    def fit(self, df: pd.DataFrame):
        for col in NUMERIC_FEATURES:
            vals = df[col].astype(float).values
            self.numeric_mean[col] = float(np.nanmean(vals))
            self.numeric_std[col] = float(np.nanstd(vals)) or 1.0

        for col in CATEGORICAL_FEATURES:
            uniques = sorted(df[col].astype(str).unique().tolist())
            self.cat_vocab[col] = {v: i + 1 for i, v in enumerate(uniques)}  # 0 = unknown/unseen

        return self

    def transform(self, df: pd.DataFrame):
        numeric = np.zeros((len(df), len(NUMERIC_FEATURES)), dtype=np.float32)
        for i, col in enumerate(NUMERIC_FEATURES):
            vals = df[col].astype(float).fillna(self.numeric_mean[col]).values
            numeric[:, i] = (vals - self.numeric_mean[col]) / self.numeric_std[col]

        categorical = np.zeros((len(df), len(CATEGORICAL_FEATURES)), dtype=np.int64)
        for i, col in enumerate(CATEGORICAL_FEATURES):
            vocab = self.cat_vocab[col]
            categorical[:, i] = df[col].astype(str).map(lambda v: vocab.get(v, 0)).values

        return numeric, categorical

    def vocab_sizes(self):
        # +1 for the reserved unknown/missing index (0)
        return {col: len(v) + 1 for col, v in self.cat_vocab.items()}

    def save(self, path):
        payload = {
            "numeric_mean": self.numeric_mean,
            "numeric_std": self.numeric_std,
            "cat_vocab": self.cat_vocab,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            payload = json.load(f)
        p = cls()
        p.numeric_mean = payload["numeric_mean"]
        p.numeric_std = payload["numeric_std"]
        p.cat_vocab = payload["cat_vocab"]
        return p


class FraudDataset(Dataset):
    def __init__(self, df: pd.DataFrame, preprocessor: Preprocessor):
        self.df = df.reset_index(drop=True)
        numeric, categorical = preprocessor.transform(self.df)
        self.numeric = torch.tensor(numeric, dtype=torch.float32)
        self.categorical = torch.tensor(categorical, dtype=torch.long)
        self.is_fraud = torch.tensor(self.df["is_fraud"].astype(np.float32).values, dtype=torch.float32)

        action_to_idx = {a: i for i, a in enumerate(ACTION_LABELS)}
        self.action_label = torch.tensor(
            self.df["action_label"].map(action_to_idx).fillna(0).astype(np.int64).values,
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return {
            "numeric": self.numeric[idx],
            "categorical": self.categorical[idx],
            "is_fraud": self.is_fraud[idx],
            "action_label": self.action_label[idx],
        }


def load_datasets(processed_dir, sample_n=None):
    """Loads train/val/test, fits the preprocessor on train only.
    sample_n: if set, subsamples train for a fast smoke test."""
    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"), low_memory=False)
    val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"), low_memory=False)
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"), low_memory=False)

    if sample_n is not None and sample_n < len(train_df):
        train_df = train_df.sample(n=sample_n, random_state=0).reset_index(drop=True)

    preprocessor = Preprocessor().fit(train_df)

    train_ds = FraudDataset(train_df, preprocessor)
    val_ds = FraudDataset(val_df, preprocessor)
    test_ds = FraudDataset(test_df, preprocessor)

    return train_ds, val_ds, test_ds, preprocessor