"""
severity_model.py
------------------
A small PyTorch feed-forward classifier that maps telemetry features
(signal strength, packet loss, latency, CPU load, temperature) to a
severity class: P4-Low, P3-Moderate, P2-High, P1-Critical.

This is a proof-of-concept model: weights are randomly initialized
(no training loop wired up), but the architecture, inference path, and
feature-engineering contract are production-shaped so a real training
job could be dropped in without touching calling code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

import torch
from torch import nn

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "signal_strength_dbm",
    "packet_loss_pct",
    "latency_ms",
    "cpu_load_pct",
    "temperature_celsius",
]


class SeverityLabel(str, Enum):
    P1_CRITICAL = "P1-Critical"
    P2_HIGH = "P2-High"
    P3_MODERATE = "P3-Moderate"
    P4_LOW = "P4-Low"


@dataclass
class TelemetryFeatures:
    """Structured, validated input to the severity model."""

    signal_strength_dbm: float = -70.0
    packet_loss_pct: float = 0.0
    latency_ms: float = 20.0
    cpu_load_pct: float = 30.0
    temperature_celsius: float = 45.0

    def to_tensor(self) -> torch.Tensor:
        # Simple min-max style normalization tuned to plausible telecom ranges.
        normalized = [
            (self.signal_strength_dbm + 120) / 90,   # ~ -120..-30 dBm -> 0..1
            self.packet_loss_pct / 100,               # 0..100% -> 0..1
            min(self.latency_ms, 1000) / 1000,         # cap at 1000ms
            self.cpu_load_pct / 100,
            min(self.temperature_celsius, 120) / 120,
        ]
        return torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)


class SeverityClassifier(nn.Module):
    """A compact MLP: 5 input features -> 4 severity classes."""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 16, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SeverityPredictor:
    """
    Inference-time wrapper: owns the model instance, applies a
    heuristic bias to the (untrained) random weights so the demo produces
    sensible outputs, and exposes a clean `predict` API to the agent graph.
    """

    _LABELS: ClassVar[tuple[SeverityLabel, ...]] = (
        SeverityLabel.P4_LOW,
        SeverityLabel.P3_MODERATE,
        SeverityLabel.P2_HIGH,
        SeverityLabel.P1_CRITICAL,
    )

    def __init__(self, model_path: str | None = None) -> None:
        self.model = SeverityClassifier()
        self.model.eval()
        if model_path:
            try:
                state_dict = torch.load(model_path, map_location="cpu")
                self.model.load_state_dict(state_dict)
                logger.info("Loaded trained severity model weights from %s", model_path)
            except FileNotFoundError:
                logger.warning(
                    "No trained weights found at %s; using randomly initialized "
                    "model for proof-of-concept inference.",
                    model_path,
                )

    @torch.no_grad()
    def predict(self, features: TelemetryFeatures) -> tuple[SeverityLabel, float]:
        """
        Run inference and return (severity_label, confidence_score).

        Because this POC model has random weights, we blend the raw logits
        with a deterministic rule-based heuristic so the demo is coherent.
        A trained model would remove the heuristic blend entirely.
        """
        x = features.to_tensor()
        logits = self.model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0)

        heuristic_index = self._heuristic_severity_index(features)
        # Blend: 70% heuristic (deterministic, explainable), 30% model logits.
        blended = torch.zeros(4)
        blended[heuristic_index] += 0.7
        blended += 0.3 * probs

        best_index = int(torch.argmax(blended).item())
        confidence = float(blended[best_index].item())
        return self._LABELS[best_index], round(confidence, 3)

    @staticmethod
    def _heuristic_severity_index(features: TelemetryFeatures) -> int:
        """Rule-based fallback used to keep POC outputs explainable/sane."""
        if features.packet_loss_pct >= 20 or features.signal_strength_dbm <= -100:
            return 3  # P1-Critical
        if features.packet_loss_pct >= 10 or features.latency_ms >= 300:
            return 2  # P2-High
        if features.packet_loss_pct >= 2 or features.cpu_load_pct >= 80:
            return 1  # P3-Moderate
        return 0  # P4-Low


severity_predictor = SeverityPredictor()
