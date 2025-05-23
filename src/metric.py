import warnings
from enum import Enum

import torch


class Metrics(Enum):
    IoU = 0
    Dilated_IoU = 1
    Precision = 2
    Recall = 3
    F1_score = 4
    Dice_coeff = 5


class ConfusionMatrix:
    """Confusion matrix with methods to compute the per-class metrics in Metrics, plus accuracy.

    - Rows (dimension 0): ground truth
    - Columns (dimension 1): predicted

    Internally, stores a cumulative matrix plus a matrix holding only the data
    corresponding to the latest stored sample. The metrics for this latest-only
    matrix can be accessed by setting 'last_only=True' when calling the corresponding
    methods.
    """

    def __init__(
        self, device: torch.device, num_classes: int, diou_window: int = 3, epsilon: float = 1e-8
    ):
        """Creates a ConfusionMatrix.

        Args:
            device (torch.device): device where the interal matrices will be kept.
            num_classes (int): number of target classification classes.
            diou_window (int, optional): dilation kernel width to compute dilated IoU.
                Defaults to 3.
            epsilon (float, optional): epsilon to avoid divison by 0. Defaults to 1e-8.
        """

        if diou_window % 2 != 1:
            warnings.warn("Dilated IoU kernel width is not odd.", stacklevel=2)
        self.m = torch.zeros((num_classes, num_classes)).to(device)
        self.dm = torch.zeros_like(self.m).to(device)  # For dilated IoU counts
        self.m_last = torch.zeros_like(self.m).to(device)  # Non-cumulative counts
        self.dm_last = torch.zeros_like(self.m).to(device)
        self.kernel = torch.ones((1, 1, diou_window, diou_window), dtype=torch.float).to(device)
        self.pad = diou_window // 2
        self.num_classes = num_classes
        self.diou_window = diou_window
        self.epsilon = epsilon
        self.device = device
        self.metric_funcs = [
            self.IoU,
            self.dilatedIoU,
            self.precision,
            self.recall,
            self.f1_score,
            self.dice_coeff,
        ]

    def __add__(self, other: "ConfusionMatrix") -> "ConfusionMatrix":
        """Adds the cumulative results stored in another ConfusionMatrix.

        The latest-only internal matrix is left as-is.

        Returns a new ConfusionMatrix object.
        """

        new_matrix = ConfusionMatrix(self.device, self.num_classes, self.diou_window)
        new_matrix.m = self.m + other.m
        new_matrix.dm = self.dm + other.dm
        return new_matrix

    def copy(self) -> "ConfusionMatrix":
        new_matrix = ConfusionMatrix(self.device, self.num_classes, self.diou_window)
        new_matrix.m = self.m.clone()
        new_matrix.dm = self.dm.clone()
        new_matrix.m_last = self.m_last.clone()
        new_matrix.dm_last = self.dm_last.clone()
        return new_matrix

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        """Updates the matrix with the ground truth and prediction for the latest sample.

        Predictions and ground truth should be provided in integer label format,
        not as a one-hot encoding or logits.

        Args:
            pred (torch.Tensor): prediction for the latest sample.
            gt (torch.Tensor): ground truth for the latest sample.
        """

        for i in range(self.num_classes):  # ground truth
            for j in range(self.num_classes):  # predicted
                gt_label = gt == i
                pred_label = pred == j
                self.m_last[i, j] = (gt_label & pred_label).sum()

                # conv2d actually applies the cross-correlation operator, but it
                # does not matter because the filter is symmetrical
                pred_label_blur = torch.nn.functional.conv2d(
                    pred_label.float(), self.kernel, padding=self.pad
                ).squeeze()
                gt_label_blur = torch.nn.functional.conv2d(
                    gt_label.float(), self.kernel, padding=self.pad
                ).squeeze()
                self.dm_last[i, j] = (
                    ((pred_label_blur > 0) & gt_label) | ((gt_label_blur > 0) & pred_label)
                ).sum()

        self.m += self.m_last
        self.dm += self.dm_last

    def reset(self):
        """Resets the internal cumulative matrix, but not the latest-only matrix."""

        self.m[:, :] = 0
        self.dm[:, :] = 0

    def overall_accuracy(self, last_only: bool = False) -> torch.Tensor:
        m = self.m_last if last_only else self.m
        return m.trace() / m.sum()

    def IoU(self, label: int, last_only: bool = False) -> torch.Tensor:
        m = self.m_last if last_only else self.m
        intersection = m[label][label]
        union = m[label, :].sum() + m[:, label].sum() - intersection
        return intersection / (union + self.epsilon)

    def dilatedIoU(self, label: int, last_only: bool = False) -> torch.Tensor:
        m = self.m_last if last_only else self.m
        dm = self.dm_last if last_only else self.dm
        intersection = dm[label][label]
        union = m[label, :].sum() + m[:, label].sum() - m[label][label]
        return intersection / (union + self.epsilon)

    def precision(self, label: int, last_only: bool = False) -> torch.Tensor:
        m = self.m_last if last_only else self.m
        correct = m[label][label]
        pred_pos = m[:, label].sum()
        return correct / (pred_pos + self.epsilon)

    def recall(self, label: int, last_only: bool = False) -> torch.Tensor:
        m = self.m_last if last_only else self.m
        correct = m[label][label]
        true_pos = m[label, :].sum()
        return correct / (true_pos + self.epsilon)

    def f1_score(self, label: int, last_only: bool = False) -> torch.Tensor:
        p = self.precision(label, last_only)
        r = self.recall(label, last_only)
        return 2 * p * r / (p + r + self.epsilon)

    def dice_coeff(self, label: int, last_only: bool = False) -> torch.Tensor:
        m = self.m_last if last_only else self.m
        tp = m[label][label]
        fp = m[:, label].sum() - tp
        fn = m[label, :].sum() - tp
        return (2 * tp) / (2 * tp + fp + fn + self.epsilon)

    def per_class_pixels(self, gt: bool, last_only: bool = False) -> torch.Tensor:
        """Returns the per-class number of pixels registered in the matrix.

        Args:
            gt (bool): if True, will return ground truth pixels. Otherwise, will
                return predicted pixels.
            last_only (bool, optional): whether to consider only the results for
                the latest stored sample. Defaults to False.

        Returns:
            torch.Tensor: 1D tensor containing the number of (predicted or ground
                truth) pixels for each class.
        """

        m = self.m_last if last_only else self.m
        return m.sum(dim=1 if gt else 0)

    def all_per_class_metrics(self, last_only: bool = False) -> torch.Tensor:
        """Returns all per-class metrics for all classes.

        Args:
            last_only (bool, optional): whether to consider only the results for
                the latest stored sample. Defaults to False.

        Returns:
            torch.Tensor: 2D tensor containing all per-class metrics for all classes.
                Classes are indexed along dimension 0 and metrics along dimension 1.
        """

        all_metrics = torch.empty((self.num_classes, len(Metrics))).to(self.device)
        for cl in range(self.num_classes):
            for metric in Metrics:
                metric_func = self.metric_funcs[metric.value]
                all_metrics[cl][metric.value] = metric_func(cl, last_only)
        return all_metrics
