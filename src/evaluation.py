from typing import Optional
import math
import numpy as np
from dataclasses import dataclass, asdict
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_curve,
    auc,
    brier_score_loss,
    log_loss,
)


@dataclass
class Evaluation:
    """
    Given a set of predicted and true labels return a model evaluation
    """

    balanced_accuracy: float
    f1: float
    area_under_curve: float
    brier_score: float
    kl_divergence: float
    expected_calibration_error: float
    log_loss: float

    structure_learning_time: Optional[float] = None
    parameter_learning_time: Optional[float] = None
    inference_time: Optional[float] = None

    def __init__(self, y_predicted: list[int], y_true: list[int]):
        """
        Returns a set of common model evaluation metrics
        """
        y_predicted_binary = (np.asarray(y_predicted) >= 0.5).astype(int)

        # Area under curve math
        fpr, tpr, _ = roc_curve(y_true, y_predicted, pos_label=1)

        # KL divergence math
        P = np.asarray(y_true) + 0.00001
        Q = np.asarray(y_predicted) + 0.00001

        # Expected calibration loss math
        N = len(y_true)
        total_bins = math.ceil(math.log2(N) + 1)
        probability_true, probability_predicted = calibration_curve(
            y_true, y_predicted, n_bins=total_bins, strategy="uniform"
        )
        bin_counts, _ = np.histogram(y_predicted, bins=total_bins, range=(0, 1))
        nonempty = bin_counts > 0
        bin_weights = bin_counts[nonempty] / np.sum(bin_counts[nonempty])

        self.balanced_accuracy = balanced_accuracy_score(y_true, y_predicted_binary)
        self.f1 = f1_score(y_true, y_predicted_binary)
        self.area_under_curve = auc(fpr, tpr)
        self.brier_score = brier_score_loss(y_true, y_predicted)
        self.kl_divergence = np.sum(P * np.log(P / Q))
        self.expected_calibration_error = np.sum(
            bin_weights * np.abs(probability_true - probability_predicted)
        )
        self.log_loss = log_loss(y_true, y_predicted)

    def to_dict(self) -> dict:
        """
        Utility method to convert to dictionary
        """
        return {key: value for key, value in asdict(self).items()}
