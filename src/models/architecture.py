
Architecture · PY
"""
Shared backbone, three heads:
  1. prediction_head  -> fraud probability (the core task)
  2. explanation_head -> per-feature attribution vector (the audit trail;
                          trained via the FastSHAP-style objective against
                          the TreeSHAP oracle -- see src/explainability/,
                          NOT yet wired into the loss in this file)
  3. action_head      -> auto_clear / auto_flag / escalate (the triage
                          decision itself, learned rather than hand-thresholded)
 
Three named model sizes, deliberately scaled to synthetic-dataset volume
rather than copied from any guess about Vulcan's real parameter count --
see the ablation runner in src/evaluation/ for the empirical justification.
"""
 
import torch
import torch.nn as nn
 
from .tokenizer import FeatureTokenizer
from .feature_list import N_FEATURE_TOKENS, ACTION_LABELS
 
MODEL_CONFIGS = {
    "small": dict(hidden_dim=64, n_layers=4, n_heads=4, ff_dim=256, dropout=0.1),
    "medium": dict(hidden_dim=128, n_layers=6, n_heads=8, ff_dim=512, dropout=0.15),
    "target": dict(hidden_dim=256, n_layers=8, n_heads=16, ff_dim=1024, dropout=0.2),
}
 
 
class FraudTransformer(nn.Module):
    def __init__(self, cat_vocab_sizes, config_name="small"):
        super().__init__()
        cfg = MODEL_CONFIGS[config_name]
        self.config_name = config_name
        self.hidden_dim = cfg["hidden_dim"]
 
        self.tokenizer = FeatureTokenizer(cfg["hidden_dim"], cat_vocab_sizes)
 
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg["hidden_dim"],
            nhead=cfg["n_heads"],
            dim_feedforward=cfg["ff_dim"],
            dropout=cfg["dropout"],
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg["n_layers"])
 
        self.prediction_head = nn.Linear(cfg["hidden_dim"], 1)
        # per-TOKEN readout, not a single Linear off the pooled CLS vector --
        # each feature's own final representation gets its own attribution
        # score. Asking one compressed CLS vector to reconstruct N separate
        # per-feature numbers is a real capacity bottleneck; reading each
        # feature's own contextualized token avoids that entirely.
        self.explanation_head = nn.Linear(cfg["hidden_dim"], 1)
        self.action_head = nn.Linear(cfg["hidden_dim"], len(ACTION_LABELS))
 
    def forward(self, numeric, categorical, keep_mask=None):
        tokens = self.tokenizer(numeric, categorical, keep_mask=keep_mask)  # (B, 1+F, D)
        encoded = self.encoder(tokens)                                      # (B, 1+F, D)
        cls_repr = encoded[:, 0, :]                                          # (B, D)
        feature_repr = encoded[:, 1:, :]                                    # (B, F, D) -- each feature's own token
 
        fraud_logit = self.prediction_head(cls_repr).squeeze(-1)           # (B,)
        attribution = self.explanation_head(feature_repr).squeeze(-1)      # (B, F)
        action_logits = self.action_head(cls_repr)                          # (B, 3)
 
        return {
            "fraud_logit": fraud_logit,
            "attribution": attribution,
            "action_logits": action_logits,
            "cls_repr": cls_repr,
        }
 
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
 
