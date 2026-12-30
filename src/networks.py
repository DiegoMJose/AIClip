"""The PyTorch networks. Architecture only; no loading, training or scoring here.
"""

import torch
import torch.nn as nn

from features import FEATURE_CONFIG


class ContentClassifierNet(nn.Module):
    """
    Multi-class classifier for content type prediction.

    Input: 22 features (visual + audio)
    Output: 8 classes (reaction, gameplay, tutorial, etc.)
    """

    def __init__(self, input_size: int = 22, num_classes: int = 8):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ViralPredictorNet(nn.Module):
    """
    Regression network for viral score prediction.

    Input: 27 features (22 base + 5 metadata)
    Output: 1 value (viral score 0-10)
    """

    def __init__(self, input_size: int = 27):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()  # Output 0-1, then scale to 0-10
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * 10.0  # Scale to 0-10


class ClipApprovalNet(nn.Module):
    """
    Binary classifier for clip approval prediction.

    Input: 22 features (visual + audio)
    Output: 2 classes (reject, approve)
    """

    def __init__(self, input_size: int = 22):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(48, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(24, 2)  # 2 classes: reject=0, approve=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
