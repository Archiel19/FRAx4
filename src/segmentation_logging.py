import csv
import logging
import os
from abc import ABC
from typing import Union

import numpy as np
import torch
from metric import ConfusionMatrix, Metrics
from PIL import Image
from PIL.Image import Image as PILImage

import wandb


class SegmentationLogger(ABC):
    """Stores common logging functionality for derived segmentation logging classes."""

    def __init__(self, args: dict, device: torch.device):
        """
        Args:
            args (dict): main script arguments.
            device (torch.device): device where metrics will be stored.
        """

        self.args = args
        self.device = device
        self.figures_dir = os.path.join(self.args.output_dir, "figures")

        # Logger
        logfile = os.path.join(args.output_dir, "log.txt")
        self.logger = logging.getLogger("Segmentation Model")
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        file_handler = logging.FileHandler(logfile, mode="w" if args.phase == "test" else "a")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        # Segmentation classes
        self.class_names = args.class_names
        self.class_colors = [[ch / 255.0 for ch in color] for color in args.class_colors]
        self.num_classes = len(self.class_names)
        self.matrix = ConfusionMatrix(self.device, self.num_classes, self.args.diou_window)
        self.log_settings()

    def log_settings(self):
        self.logger.info(f"U-Net checkpoint dir: {os.path.abspath(self.args.unet_checkpoint_dir)}")
        self.logger.info(f"U-Net checkpoint name: {self.args.unet_checkpoint_name}")
        self.logger.info(f"U-Net norm type: {self.args.unet_norm}")
        self.logger.info(f"U-Net padding mode: {self.args.unet_padding_mode}")
        self.logger.info(f"U-Net num stages: {self.args.unet_num_stages}")
        self.logger.info(f"U-Net kernel sizes: {self.args.unet_kernel_sizes}")
        self.logger.info(f"U-Net strides: {self.args.unet_strides}")
        if self.args.gan_checkpoint_dir:
            self.logger.info(f"CycleGAN checkpoint dir: {self.args.gan_checkpoint_dir}")
            self.logger.info(f"CycleGAN checkpoint name: {self.args.gan_checkpoint_name}")
        self.logger.info(f"Input path: {os.path.abspath(self.args.input_path)}")
        if self.args.labels_path:
            self.logger.info(f"Labels path: {os.path.abspath(self.args.labels_path)}")
        if self.args.modern_path:
            self.logger.info(f"Modern dir: {os.path.abspath(self.args.modern_path)}")
        self.logger.info(f"Output dir: {os.path.abspath(self.args.output_dir)}")
        self.logger.info(f"Split config path: {os.path.abspath(self.args.split_config_path)}")
        self.logger.info(f"Split key: {self.args.split_key}")
        self.logger.info(f"Classes: {self.args.class_names}")
        self.logger.info(f"Class colors: {self.args.class_colors}")
        self.logger.info(f"Crop size: {self.args.crop_size}")
        self.logger.info(f"Resize size: {self.args.resize_size}")
        self.logger.info(f"Device ID: {self.args.device_id}")
        self.logger.info(f"Dilated IoU window: {self.args.diou_window}")
        self.logger.info(f"Loss type: {self.args.loss_type}")
        self.logger.info("====================================")

    def info(self, message: str):
        self.logger.info(message)

    def log_figures(self, sample_name: str, image_dict: dict[str, torch.Tensor]):
        """Saves the images in image_dict in a subdirectory with the given name.

        Args:
            sample_name (str): used to name the subdirectory where the images
                will be saved.
            image_dict (dict[str, torch.Tensor]): dictionary of single images.
        """

        for key, tensor in image_dict.items():
            if tensor.shape[-3] == 1:  # Encoded labels or pred
                out = torch.ones_like(image_dict["image"])
                tensor = tensor.squeeze(dim=0)
                for label in range(self.num_classes):
                    for c in range(3):
                        out[c, tensor == label] = self.class_colors[label][c]
                self._save_image(tensor, sample_name, f"{key}_raw.png")
                tensor = out
            self._save_image(tensor, sample_name, f"{key}.jpeg")

    def _write_aggregated_metrics(self, metrics: torch.Tensor, phase: str) -> dict[str, float]:
        """Logs all per-class and mean metrics.

        Args:
            metrics (torch.Tensor): 2D tensor containing the value of each metric
                for each class. Classes should be indexed along dimension 0, and
                metrics along dimension 1.
            phase (str): used to group the metrics when logging to wandb.
                E.g.: "train", "val".

        Returns:
            dict[str, float]: per-class and mean metrics structured as a dictionary,
                for logging to wandb.
        """

        avg_metrics = metrics[1:].mean(dim=0)  # Exclude background
        met_dict = {}
        for metric in Metrics:
            met_string = ""
            for class_i in range(self.num_classes):
                class_name = self.class_names[class_i]
                value = metrics[class_i, metric.value]
                met_dict[f"{phase}/{metric.name}/{class_name}"] = value.item()
                met_string += f" [{class_name}: {value}]"
            met_dict[f"{phase}/{metric.name}/Mean"] = avg_metrics[metric.value].item()
            met_string += f" [Mean: {avg_metrics[metric.value]}]"
            self.logger.info(f"[Per class {metric.name}]{met_string}")
        return met_dict

    def _save_image(self, image_or_tensor: Union[PILImage, torch.Tensor], subdir: str, name: str):
        """Saves an image or tensor to disk. Tensors are converted to images.

        Args:
            image_or_tensor (Union[PILImage, torch.Tensor]): image or tensor to save.
            subdir (str): name of the subdirectory (within the figure directory)
                where the image should be saved. Will be created if it does not exist.
            name (str): the image will be saved with this name. Should include the
                extension.
        """

        if isinstance(image_or_tensor, torch.Tensor):
            if len(image_or_tensor.shape) == 3:
                image_or_tensor = image_or_tensor.permute(1, 2, 0)
                mult = 255
            else:
                mult = 1
            image_or_tensor = Image.fromarray((mult * image_or_tensor.cpu().numpy()).astype(np.uint8))
        subdir = os.path.join(self.figures_dir, subdir)
        os.makedirs(subdir, exist_ok=True)
        image_or_tensor.save(os.path.join(subdir, name))


class SegmentationLoggerTest(SegmentationLogger):
    """Implements test logging.

    By default, metrics are accumulated over the test set and logged only once
    at the end; and no figures are logged.

    If --log_metrics_per_tile is enabled, per-sample metrics are also logged.

    If --log_figures is enabled, figures are logged for each sample independently
    of the value of the previous option.

    Also provides specific functionality to log per-fold and total metrics in the case
    of cross-validation testing.
    """

    def __init__(self, args: dict, device: torch.device):
        super().__init__(args, device)
        self.global_matrix = None

    def log_settings(self):
        self.logger.info("Mode: test")
        if self.args.cross_val or self.args.test_with_average:
            self.logger.info(f"Num folds for cross val: {self.args.num_folds}")
            if self.args.cross_val:
                self.logger.info("Predicting with separate models")
            else:
                self.logger.info("Predicting with average of all models")
        super().log_settings()

    def log_iteration(self, sample_name: str, batch: dict[str, torch.Tensor]):
        """Updates metrics and optionally logs figures and metrics for the latest sample."""

        if "labels" not in batch:
            batch["labels"] = torch.zeros_like(batch["pred"])
        self.matrix.update(batch["pred"], batch["labels"])
        if self.args.log_figures:
            self.log_figures(sample_name, batch)
        if self.args.log_metrics_per_tile:
            self._write_metrics(sample_name, self.matrix, last_only=True)
            self.logger.info("------------------------------------")

    def log_epoch(self, title: str, end_cross_val: bool = False):
        """Logs the final accumulated metrics and prints a summary.

        In the case of cross-validation testing, can be called both at the end
        of each fold and after all folds have been traversed. In the latter case,
        end_cross_val should be set to True to consider the global accumulated
        metrics for all folds instead of just the latest fold.

        Args:
            title (str): title for the metric report.
            end_cross_val (bool, optional): should only be set to True after traversing
                all folds when running cross-validation testing, to fetch the
                metrics accumulated over all folds. Defaults to False.
        """

        matrix = self.global_matrix if end_cross_val else self.matrix
        self._write_metrics(title, matrix, last_only=False)
        self.logger.info("====================================")
        self._write_final_summary(title, matrix)
        self.logger.info("====================================")

    def on_fold_end(self):
        """Accumulates the latest fold metrics in a global matrix and resets the main matrix."""

        if self.global_matrix is None:
            self.global_matrix = self.matrix.copy()
        else:
            self.global_matrix += self.matrix
        self.matrix.reset()

    def _write_metrics(self, title: str, matrix: ConfusionMatrix, last_only: bool):
        """Logs overall accuracy, mean and per-class metrics.

        By default, logs metrics aggregated over all samples.

        Args:
            title (str): title for the metric report.
            matrix (ConfusionMatrix): confusion matrix from which metrics will be
                computed: either main matrix or global cross-validation matrix.
            last_only (bool): whether to report metrics for the latest sample only.
        """
        metrics = matrix.all_per_class_metrics(last_only)
        accuracy = matrix.overall_accuracy(last_only)
        self.logger.info(f"Test [{title}] [Overall accuracy: {accuracy}]")
        self._write_aggregated_metrics(metrics, "Test")

    def _write_final_summary(self, title: str, matrix: ConfusionMatrix):
        """Logs and prints a final overall accuracy and metric summary.

        Args:
            title (str): title for the final metric report.
            matrix (ConfusionMatrix): confusion matrix from which metrics will be
                computed: either main matrix or global cross-validation matrix.
        """

        metrics = matrix.all_per_class_metrics()
        accuracy = matrix.overall_accuracy()
        avg_metrics = metrics[1:].mean(dim=0)  # Exclude background
        met_string = f"SUMMARY [{title}]: [Overall accuracy: {accuracy * 100.0:.2f}]"
        met_string += f" [Mean dIoU: {avg_metrics[Metrics.Dilated_IoU.value] * 100.0:.2f}]"
        for class_i in range(1, self.num_classes):  # No background
            class_name = self.class_names[class_i]
            diou = metrics[class_i, Metrics.Dilated_IoU.value]
            met_string += f" [{class_name} dIoU: {diou * 100.0:.2f}]"
        self.logger.info(met_string)
        print(met_string)


class SegmentationLoggerDensities(SegmentationLoggerTest):
    """Variation of SegmentationLoggerTest that logs class density predictions.

    Disables standard metric logging.

    If --log_metrics_per_tile is enabled, stores CSV files with the per-class
    number of pixels of each tile and the proportion of each class in each tile,
    instead of logging per-class metrics.

    If --log_figures is enabled, logs per-class density images of size 3x3 pixels
    instead of all the images in the batch.
    """

    def __init__(self, args: dict, device: torch.device):
        super().__init__(args, device)

        if args.log_metrics_per_tile:
            self.csv_out = os.path.join(self.args.output_dir, "densities.csv")
            self.pixels_out = os.path.join(self.args.output_dir, "pixels.csv")

            for out in (self.csv_out, self.pixels_out):
                with open(out, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Tile"] + self.class_names)

    def log_iteration(self, sample_name: str, batch: dict[str, torch.Tensor]):
        if "labels" not in batch:
            batch["labels"] = torch.zeros_like(batch["pred"])
        self.matrix.update(batch["pred"], batch["labels"])

        log_gt = "modern" in self.args.input_path
        per_class_px = self.matrix.per_class_pixels(gt=log_gt, last_only=True)
        total = per_class_px.sum()

        if self.args.log_figures:
            for class_i, class_name in enumerate(self.class_names):
                pixels = per_class_px[class_i]
                color = torch.Tensor(self.class_colors[class_i] + [pixels / total])
                density_img = color[:, None, None].expand(-1, 3, 3)
                self._save_image(density_img, sample_name, f"{class_name}.png")

        if self.args.log_metrics_per_tile:
            with open(self.csv_out, "a", newline="") as f:
                csv.writer(f).writerow([sample_name] + (per_class_px / total).tolist())

            with open(self.pixels_out, "a", newline="") as f:
                csv.writer(f).writerow([sample_name] + per_class_px.int().tolist())

    def log_epoch(self, title: str, end_cross_val: bool = False):
        pass  # Disable final metric logging (would be inaccurate)


class SegmentationLoggerTrain(SegmentationLogger):
    """Implements train and validation logging.

    Logs metrics and (optionally) figures for individual batches periodically.

    Optionally logs to wandb.

    Keeps an exponential moving average of the pseudo Dice coefficient during validation,
    and of its best value across epochs.
    """

    def __init__(self, args: dict, device: torch.device):
        super().__init__(args, device)
        self.total_loss = 0.0
        self.last_dice_ema = None
        self.best_dice_ema = None
        self.epoch = 0
        self.iteration = 0
        self.num_epochs = args.n_epochs

        # Init wandb
        self.wandb_run = None
        if args.log_to_wandb:
            self.wandb_run = (
                wandb.init(project="Historical-Map-Segmentation", name=args.wandb_name, config=args)
                if not wandb.run
                else wandb.run
            )
            self.wandb_run._label(repo="Historical-Map-Segmentation")

    def load_checkpoint(self, checkpoint: dict):
        self.epoch = checkpoint["Epoch"] + 1
        self.best_dice_ema = checkpoint["Best_Dice_EMA"]

    def log_settings(self):
        self.logger.info("Mode: train")
        if self.args.continue_train:
            self.logger.info("Continuing training")
        if self.args.fold_number is not None:
            self.logger.info(f"Training on fold {self.args.fold_number}")
        self.logger.info(f"Initial lr: {self.args.initial_lr}")
        self.logger.info(f"Weight decay: {self.args.weight_decay}")
        self.logger.info(f"Epochs: {self.args.n_epochs}")
        self.logger.info(f"Batch size: {self.args.batch_size}")
        self.logger.info(f"Train iters per epoch: {self.args.train_iters_per_epoch}")
        self.logger.info(f"Val iters per epoch: {self.args.val_iters_per_epoch}")
        self.logger.info(f"Log every {self.args.log_every_n_iters} iters")
        self.logger.info(f"Store checkpoint every {self.args.save_epoch_freq} epochs")
        super().log_settings()

    def log_iteration(self, phase: str, batch: dict[str, torch.Tensor], loss: torch.Tensor):
        """Updates metrics and logs metrics (and, optionally, figures) periodically.

        Keeps an exponential moving average of the pseudo Dice coefficient during validation.

        Args:
            phase (str): "train" or "val".
            batch (dict[str, torch.Tensor]): dictionary containing at least
                the input batch, its ground truth and its prediction.
            loss (torch.Tensor): batch loss.
        """

        with torch.no_grad():
            pred = batch["pred"]
            labels = batch["labels"]
            if isinstance(pred, list):
                pred = pred[0]
                labels = labels[0]
            pred = torch.argmax(pred, dim=1, keepdim=True)
            self.matrix.update(pred, labels)
            self.total_loss += loss

            # Log metrics and figures
            if (self.iteration + 1) % self.args.log_every_n_iters == 0:
                self._write_metrics(phase, loss, last_only=True)
                if self.args.log_figures:
                    name = f"{phase}_epoch{self.epoch + 1}_iter{self.iteration + 1}"
                    log_batch = dict(batch)  # Shallow copy
                    log_batch["pred"] = pred
                    log_batch["labels"] = labels
                    for key, tensor in log_batch.items():
                        log_batch[key] = tensor[0]  # Log only first element in batch
                    super().log_figures(name, log_batch)

            # Update Dice EMA
            if phase == "val":
                metrics = self.matrix.all_per_class_metrics(True)
                avg_metrics = metrics[1:].mean(dim=0)  # Exclude background
                last_dice = avg_metrics[Metrics.Dice_coeff.value]
                if self.last_dice_ema is None:
                    self.last_dice_ema = last_dice
                else:
                    self.last_dice_ema = self.last_dice_ema * 0.9 + last_dice * 0.1
        self.iteration += 1

    def log_epoch(self, phase: str) -> bool:
        """Logs average epoch loss and metrics and resets the internal state of the logger.

        Detects if a new best exponential moving average of the pseudo Dice coefficient
        has been achieved.

        Args:
            phase (str): "train" or "val".

        Returns:
            bool: whether a new best pseudo Dice coefficient EMA has been achieved.
        """

        store_model = False
        with torch.no_grad():
            avg_loss = self.total_loss / self.iteration
            self._write_metrics(phase, avg_loss, last_only=False)
            if phase == "val":
                if self.best_dice_ema is None or self.last_dice_ema > self.best_dice_ema:
                    store_model = True
                    self.best_dice_ema = self.last_dice_ema
                    self.logger.info(
                        f"New best pseudo Dice EMA: {torch.round(self.best_dice_ema, decimals=4).item()}"
                    )
                self.last_dice_ema = None
            self.matrix.reset()
            self.iteration = 0
            self.total_loss = 0.0

            if phase == "val":
                self.epoch += 1
                self.logger.info("====================================")
            else:
                self.logger.info("------------------------------------")
        return store_model

    def _write_metrics(self, phase: str, loss: torch.Tensor, last_only: bool):
        """Logs overall accuracy, mean and per-class metrics.

        Optionally logs to wandb.

        Args:
            phase (str): "train" or "val".
            loss (torch.Tensor): current or average loss.
            last_only (bool): whether to report metrics for the latest sample only.
        """

        title = f"Epoch {self.epoch + 1}/{self.num_epochs}, iter {self.iteration + 1}"
        if not last_only:
            title = f"Epoch {self.epoch + 1}/{self.num_epochs}, average"

        metrics = self.matrix.all_per_class_metrics(last_only)
        accuracy = self.matrix.overall_accuracy(last_only)
        self.logger.info(
            f"{phase.title()} [{title}] [Avg loss: {loss}] [Overall accuracy: {accuracy}]"
        )
        log_dict = self._write_aggregated_metrics(metrics, phase)
        if self.wandb_run is not None:
            self.wandb_run.log({f"{phase}": {"Loss": loss, "Accuracy": accuracy}})
            log_dict.update({f"{phase}/Loss": loss, f"{phase}/Accuracy": accuracy})
            self.wandb_run.log(log_dict)
