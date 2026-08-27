"""
Turns one transaction (a row of numeric + categorical features) into a
sequence of tokens for the transformer -- one token per feature, plus a
prepended CLS token whose final representation feeds all three heads.

No positional encoding: this is a SET transformer (matching Vulcan's
confirmed public description), not a sequence model. Feature order carries
no meaning, so we deliberately don't add position information that would
imply otherwise.
"""

import torch
import torch.nn as nn

from .feature_list import NUMERIC_FEATURES, CATEGORICAL_FEATURES


class FeatureTokenizer(nn.Module):
    def __init__(self, hidden_dim, cat_vocab_sizes):
        super().__init__()
        self.hidden_dim = hidden_dim

        # each numeric feature gets its OWN learned projection from scalar -> embedding.
        # this is what lets the model learn "amount" and "geo_distance" differently,
        # rather than treating all numeric features identically.
        self.numeric_projections = nn.ModuleList([
            nn.Linear(1, hidden_dim) for _ in NUMERIC_FEATURES
        ])

        # each categorical feature gets its own embedding table, sized to its
        # own vocabulary (index 0 reserved for unknown/unseen values)
        self.categorical_embeddings = nn.ModuleList([
            nn.Embedding(cat_vocab_sizes[col], hidden_dim) for col in CATEGORICAL_FEATURES
        ])

        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        # dedicated "this feature was masked out" signal -- distinct from any
        # real value. Without this, masking a numeric feature to 0 is
        # indistinguishable from the feature genuinely being at its mean,
        # which silently breaks the FastSHAP coalition objective (a masked
        # feature should read as "absent," not "average").
        self.missing_embedding = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

    def forward(self, numeric, categorical, keep_mask=None):
        # numeric: (B, n_numeric), categorical: (B, n_categorical)
        # keep_mask: optional (B, n_numeric + n_categorical) bool, True = feature
        # is present. If None, every feature is treated as present (normal use).
        batch_size = numeric.shape[0]

        numeric_tokens = torch.stack(
            [proj(numeric[:, i:i + 1]) for i, proj in enumerate(self.numeric_projections)],
            dim=1,
        )  # (B, n_numeric, hidden_dim)

        categorical_tokens = torch.stack(
            [emb(categorical[:, i]) for i, emb in enumerate(self.categorical_embeddings)],
            dim=1,
        )  # (B, n_categorical, hidden_dim)

        feature_tokens = torch.cat([numeric_tokens, categorical_tokens], dim=1)  # (B, F, D)

        if keep_mask is not None:
            missing = self.missing_embedding.expand(batch_size, feature_tokens.shape[1], -1)
            keep = keep_mask.unsqueeze(-1).float()
            feature_tokens = feature_tokens * keep + missing * (1 - keep)

        cls = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, hidden_dim)

        tokens = torch.cat([cls, feature_tokens], dim=1)
        return tokens  # (B, 1 + n_numeric + n_categorical, hidden_dim)