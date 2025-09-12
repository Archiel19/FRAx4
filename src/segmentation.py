import argparse
import json
import os
import random
import warnings
from abc import ABC
from typing import Union

import numpy as np
import torch
from datasets import InfiniteSampler, SegmentationDatasetTest, SegmentationDatasetTrain
from load_models import build_unet, load_generator
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from segmentation_logging import (
    SegmentationLoggerDensities,
    SegmentationLoggerTest,
    SegmentationLoggerTrain,
)
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transforms import DownsampleSegForDSTransform, Resize, ResizedRandomCrop


def argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        type=str,
        default="../FRAx4/Cassini/historical/raster/",
        help="Path to a directory containing the input raster images, or to a single image.",
    )
    parser.add_argument(
        "--labels_path",
        type=str,
        default=None,
        help="Path to a directory containing ground truth labels, or to a "
        "single labels image. Can be omitted at test time.",
    )
    parser.add_argument(
        "--modern_path",
        type=str,
        default=None,
        help="Path to a directory containing modern map images, or to a single image. "
        "Can be provided for visualization of modern alongside historical map images, "
        "or to generate fake historical maps with CycleGAN at test time.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="../output", help="Output directory for logs and figures."
    )
    parser.add_argument(
        "--split_config_path",
        type=str,
        default="dataset_splits.json",
        help="Path to a JSON file containing dataset split definitions. "
        "Unused if `split_key` is empty.",
    )
    parser.add_argument(
        "--split_key",
        type=str,
        default="",
        help="Key that identifies a dataset split definition in the file at "
        "`split_config_path`. Leave empty to use the whole dataset.",
    )
    parser.add_argument(
        "--class_names",
        nargs="+",
        type=str,
        default=["Background", "Forest", "Buildings", "Hydrography", "Road"],
        help="Segmentation class names, in label order.",
    )
    parser.add_argument(
        "--class_colors",
        nargs="+",
        type=tuple,
        default=[(255, 255, 255), (155, 235, 81), (235, 0, 41), (45, 196, 235), (235, 135, 80)],
        help="Segmentation class colors, in label order.",
    )
    parser.add_argument(
        "--crop_size",
        type=int,
        default=500,
        help="A crop of this size will be taken from each tile. At test time, "
        "non-overlapping crops (only overlapping on edges) are taken until the "
        "whole tile is covered.",
    )
    parser.add_argument(
        "--resize_size", type=int, default=256, help="Tile crops will be resized to this size."
    )
    parser.add_argument("--device_id", type=str, default="0", help="CUDA device ID, or `cpu`.")
    parser.add_argument(
        "--diou_window",
        type=int,
        default=3,
        help="Dilation kernel width, in pixels, to compute dilated IoU. Should be odd.",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        default="DC_CE",
        choices=["CE", "DC_CE"],
        help="Segmentation loss type: cross-entropy or Dice + cross-entropy.",
    )
    parser.add_argument(
        "--log_figures",
        action="store_true",
        help="Log figures periodically during training, or every iteration during testing.",
    )

    # UNet options
    unet_options = parser.add_argument_group("U-Net")
    unet_options.add_argument(
        "--unet_checkpoint_dir",
        type=str,
        default="../checkpoints",
        help="U-Net checkpoint directory.",
    )
    unet_options.add_argument(
        "--unet_norm",
        type=str,
        default="batch",
        choices=["batch", "instance"],
        help="U-Net normalization type.",
    )
    unet_options.add_argument(
        "--unet_padding_mode",
        type=str,
        default="reflect",
        choices=["reflect", "zeros"],
        help="U-Net convolution padding mode.",
    )
    unet_options.add_argument(
        "--unet_kernel_sizes",
        nargs="+",
        type=int,
        default=[3, 3, 3, 3, 3, 3, 3, 3],
        help="Convolution kernel sizes for each resolution stage, in order of increasing depth.",
    )
    unet_options.add_argument(
        "--unet_strides",
        nargs="+",
        type=int,
        default=[1, 2, 2, 2, 2, 2, 2, 2],
        help="Convolution kernel strides for each resolution stage, in order of increasing depth.",
    )

    # CycleGAN options
    gan_options = parser.add_argument_group("CycleGAN")
    gan_options.add_argument(
        "--gan_checkpoint_dir",
        type=str,
        default="",
        help="CycleGAN checkpoints directory. If empty, CycleGAN will not be loaded.",
    )
    gan_options.add_argument(
        "--gan_checkpoint_name",
        type=str,
        default="latest",
        help="CycleGAN checkpoint to be loaded.",
    )

    subparsers = parser.add_subparsers(dest="phase")
    subparsers.required = True
    train = subparsers.add_parser("train", help="Train U-Net")

    # Train options
    train.add_argument(
        "--continue_train",
        action="store_true",
        help="Resume training from a previous U-Net checkpoint.",
    )
    train.add_argument(
        "--unet_checkpoint_name",
        type=str,
        default="latest",
        help="U-Net checkpoint to be loaded from `unet_checkpoint_dir`, if continuing training (default: 'latest').",
    )
    train.add_argument("--seed", type=int, default=None, help="Random seed (optional).")
    train.add_argument(
        "--batch_size", type=int, default=32, help="Batch size used for training and validation."
    )
    train.add_argument("--initial_lr", type=float, default=1e-2, help="Initial learning rate.")
    train.add_argument(
        "--weight_decay",
        type=float,
        default=3e-5,
        help="Weight decay for stochastic gradient descent.",
    )
    train.add_argument(
        "--save_epoch_freq",
        type=int,
        default=10,
        help="Checkpoints will be saved every 'save_epoch_freq' epochs.",
    )
    train.add_argument(
        "--n_epochs",
        type=int,
        default=200,
        help="Total number of epochs. An epoch is defined by a number of training "
        "and validation iterations: `train_iters_per_epoch` and `val_iters_per_epoch`.",
    )
    train.add_argument("--train_iters_per_epoch", type=int, default=250)
    train.add_argument("--val_iters_per_epoch", type=int, default=50)
    train.add_argument(
        "--log_every_n_iters",
        type=int,
        default=50,
        help="Frequency for logging metrics and (optionally) figures. Applies to "
        "both training and validation.",
    )
    train.add_argument(
        "--fold_number",
        type=int,
        default=None,
        help="Number of the fold defining a train/val/test split, for cross-validation training.",
    )
    train.add_argument(
        "--log_to_wandb",
        action="store_true",
        help="Log metrics to Weights & Biases in addition to the local log.",
    )
    train.add_argument(
        "--wandb_name", type=str, default="FRAx4", help="Weights & Biases experiment name."
    )

    # Test options
    test = subparsers.add_parser("test", help="Test a segmentation baseline")
    test.add_argument(
        "--unet_checkpoint_name",
        type=str,
        default="best",
        help="U-Net checkpoint to be loaded for testing from `unet_checkpoint_dir`.",
    )
    test_func = test.add_mutually_exclusive_group()
    test_func.add_argument(
        "--cross_val",
        action="store_true",
        help="Test an ensemble of models trained on different cross-validation folds, "
        "each of them on the corresponding held-out fold.",
    )
    test_func.add_argument(
        "--test_with_average",
        action="store_true",
        help="Predict over the test set with the average of an ensemble of models.",
    )
    test.add_argument(
        "--num_folds",
        type=int,
        default=7,
        help="Number of folds for `--cross_val` testing; or number of models for "
        "`--test_with_average`.",
    )
    test.add_argument(
        "--log_metrics_per_tile",
        action="store_true",
        help="Log individual metrics for each tile in the test set, instead of only "
        "the final metrics.",
    )
    test.add_argument(
        "--log_densities",
        action="store_true",
        help="Log class density images and metrics instead of standard logging.",
    )
    test.add_argument(
        "--generate_fake_hist",
        action="store_true",
        help="Generate fake historical images during the prediction. "
        "Requires CycleGAN and supplying a valid `--modern_path`.",
    )

    args = parser.parse_args()
    for key, val in vars(args).items():
        if ('dir' in key or 'path' in key) and val is not None:
            setattr(args, key, os.path.abspath(val))

    if len(args.unet_kernel_sizes) != len(args.unet_strides):
        raise Exception("Length of U-Net kernel sizes and U-Net strides should be the same.")
    args.unet_num_stages = len(args.unet_kernel_sizes)
    args.unet_kernel_sizes = [[k, k] for k in args.unet_kernel_sizes]
    args.unet_strides = [[s, s] for s in args.unet_strides]
    return args


class Segmentation(ABC):
    """Stores common functionality for SegmentationTester and SegmentationTrainer."""

    def __init__(self, args: dict):
        self.args = args
        if args.split_key:
            with open(args.split_config_path) as f:
                split_config = json.load(f)
                self.split_config = split_config[args.split_key]
        else:
            self.split_config = {}
        if args.device_id == "cpu" or not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = f"cuda:{args.device_id}"
        self.model = build_unet(args).to(self.device)
        self.deep_supervision_transform = None
        self.generatorHtoM = None
        self.generatorMtoH = None
        if args.gan_checkpoint_dir:
            self.generatorHtoM = load_generator(args, HtoM=True).to(self.device)
        os.makedirs(self.args.output_dir, exist_ok=True)

    def load_checkpoint(self, model: nn.Module, basename: str) -> dict:
        checkpoint_path = os.path.join(self.args.unet_checkpoint_dir, f"{basename}.ckpt")
        if not os.path.exists(checkpoint_path):
            raise Exception(f"U-Net checkpoint {checkpoint_path} not found.")
        print(f"Loading {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["Model"], strict=False)
        return checkpoint

    def process_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out_batch = dict()
        out_batch["image"] = batch["image"].float().to(self.device)
        out_batch["seg_target"] = out_batch["image"]
        if self.generatorHtoM is not None:
            out_batch["fakeM"] = (self.generatorHtoM(out_batch["image"]) + 1.0) / 2.0
            out_batch["seg_target"] = out_batch["fakeM"]
        if "labels" in batch:
            out_batch["labels"] = batch["labels"].long().to(self.device)
            if self.deep_supervision_transform is not None:
                out_batch["labels"] = self.deep_supervision_transform(out_batch["labels"])
        if "modern" in batch:
            out_batch["modern"] = batch["modern"].float().to(self.device)
            if self.generatorMtoH is not None:
                out_batch["fakeH"] = (self.generatorMtoH(out_batch["modern"]) + 1.0) / 2.0
        return out_batch

    def predict(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = self.process_batch(batch)
        batch["pred"] = self.model(batch.pop("seg_target"))
        return batch


class SegmentationTester(Segmentation):
    """Implements three segmentation testing modalities.

    1. Standard testing: with one model, on the whole test set.
    2. Cross-validation testing: tests each model on the corresponding left-out fold.
    3. Average testing: tests with the average of all per-fold models, on the whole test set.

    If no test split is specified, tests on the whole dataset.

    Additional options (when logging figures):
    - Density prediction: logs per-tile class density images instead of batch images.
    - Fake historical map generation: if a CycleGAN model and modern map images are supplied.
    """

    def __init__(self, args: dict):
        super().__init__(args)
        if args.generate_fake_hist:
            if args.gan_checkpoint_dir:
                self.generatorMtoH = load_generator(args, HtoM=False).to(self.device)
            else:
                warnings.warn(
                    "`generate_fake_hist` enabled, but `gan_checkpoint_dir` is empty. "
                    "Fake historical maps will not be generated.",
                    stacklevel=2,
                )
        if args.cross_val or args.test_with_average:
            if args.num_folds <= 0:
                raise Exception("Number of folds should be > 0")
            if "fold1" not in os.listdir(self.args.unet_checkpoint_dir):
                raise Exception(
                    f"No per-fold trained models found in {self.args.unet_checkpoint_dir}"
                )
            if args.cross_val:
                if "fold1" not in self.split_config:
                    raise Exception(
                        f"Split key `{args.split_key}` for split file {args.split_config_path}"
                        f" should contain fold specifications, starting from fold1"
                    )
        if self.args.log_densities:
            self.logger = SegmentationLoggerDensities(self.args, self.device)
        else:
            self.logger = SegmentationLoggerTest(self.args, self.device)

        if not self.args.cross_val:
            test_sheets = self.split_config.get("test", None)
            self.dataset = self.build_dataset(test_sheets)
            if not self.args.test_with_average:
                self.load_and_prepare_checkpoint(self.model)

    def load_and_prepare_checkpoint(self, model: nn.Module, fold_number: int = None) -> dict:
        """Loads a checkpoint into the target model and sets it up to run evaluation.

        By default, loads `unet_checkpoint_name` from `unet_checkpoint_dir`. If
        `fold_number` is not None, looks for the corresponding per-fold checkpoint
        inside `unet_checkpoint_dir`.

        Returns:
            dict: checkpoint content.
        """

        basename = self.args.unet_checkpoint_name
        if fold_number is not None:
            basename = os.path.join(f"fold{fold_number}", basename)
        checkpoint = super().load_checkpoint(model, basename)
        model.decoder.deep_supervision = False
        model.eval()
        return checkpoint

    def build_dataset(self, test_sheets: Union[list[str], None]) -> SegmentationDatasetTest:
        """Builds an iterable dataset over the target test map sheets.

        For each tile in the test set, yields a series of patches of size `crop_size`,
        resized to `resize_size`, covering the whole tile. The patches only overlap
        at tile edges.

        Args:
            test_sheets (Union[list[str], None]): target test map sheets. If None,
                iterates over the whole dataset.

        Returns:
            SegmentationDatasetTest: test dataset iterator.
        """

        if test_sheets is None:
            print("Testing on all sheets")
        test_transforms = [Resize(resize_size=self.args.resize_size)]
        test_set = SegmentationDatasetTest(
            input_path=self.args.input_path,
            labels_path=self.args.labels_path,
            modern_path=self.args.modern_path,
            transform_list=test_transforms,
            include_sheets=test_sheets,
            patch_size=self.args.crop_size,
        )
        return test_set

    def predict(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Converts predicted logits into labels to simplify tile reconstruction."""

        pred_batch = super().predict(batch)
        pred_batch["pred"] = torch.argmax(pred_batch["pred"], dim=1, keepdims=True)
        return pred_batch

    def test(self, predict_fn: callable = None):
        if predict_fn is None:
            predict_fn = self.predict
        with torch.no_grad():
            for batch, name in tqdm(self.dataset, desc="Test", leave=False):
                pred_batch = predict_fn(batch)
                full_tile = self.dataset.store_pred_batch(pred_batch)
                if full_tile is not None:
                    self.logger.log_iteration(name, full_tile)
            sheet_name = name.split("_")[0]
            self.logger.log_epoch(title=sheet_name if self.args.cross_val else "Final")

    def test_cross_val(self, num_folds: int):
        for fold in range(num_folds):
            test_sheets = self.split_config[f"fold{fold + 1}"]["test"]
            self.logger.info(f"Fold {fold + 1}, testing on {test_sheets[0]}")
            self.dataset = self.build_dataset(test_sheets)
            self.load_and_prepare_checkpoint(self.model, fold_number=fold + 1)
            self.test()
            self.logger.on_fold_end()
        self.logger.log_epoch(title="Final", end_cross_val=True)

    def test_model_average(self, num_folds: int):
        unets = [self.model]
        for _ in range(num_folds - 1):
            unets.append(build_unet(args))

        for fold in range(num_folds):
            self.load_and_prepare_checkpoint(unets[fold], fold_number=fold + 1)
            unets[fold].to(self.device)

        def predict_model_average(batch):
            batch = self.process_batch(batch)
            seg_target = batch.pop("seg_target")
            pred = torch.stack([model(seg_target) for model in unets]).mean(axis=0)
            batch["pred"] = torch.argmax(pred, dim=1, keepdims=True)
            return batch

        self.test(predict_fn=predict_model_average)


class SegmentationTrainer(Segmentation):
    """Implements a stripped-down version of the nnU-Net training loop.

    Reference:
    Isensee, F., Jaeger, P.F., Kohl, S.A., Petersen, J., Maier-Hein, K.H.: nnu-net: a
    self-configuring method for deep learning-based biomedical image segmentation.
    Nature methods 18(2), 203–211 (2021)
    """

    def __init__(self, args: dict):
        super().__init__(args)
        if args.fold_number is not None:
            fold_name = f"fold{args.fold_number}"
            if fold_name not in self.split_config:
                raise Exception(
                    f"{fold_name} not found in split `{args.split_key}` of {args.split_config_path}"
                )
        self.model.decoder.deep_supervision = True
        self.build_dataloaders()
        self.build_loss()
        self.logger = SegmentationLoggerTrain(self.args, self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            self.args.initial_lr,
            weight_decay=self.args.weight_decay,
            momentum=0.99,
            nesterov=True,
        )
        self.scheduler = PolyLRScheduler(self.optimizer, self.args.initial_lr, self.args.n_epochs)
        self.start_epoch = 0
        self.epoch = 0
        if self.args.continue_train:
            self.resume_from_checkpoint(self.args.unet_checkpoint_name)
        os.makedirs(self.args.unet_checkpoint_dir, exist_ok=True)

    def store_checkpoint(self, basename: str):
        state_dict = {
            "Model": self.model.state_dict(),
            "Optimizer": self.optimizer.state_dict(),
            "Scheduler": self.scheduler.state_dict(),
            "Best_Dice_EMA": self.logger.best_dice_ema,
            "Epoch": self.epoch,
        }
        torch.save(state_dict, os.path.join(self.args.unet_checkpoint_dir, f"{basename}.ckpt"))

    def resume_from_checkpoint(self, basename: str):
        checkpoint = super().load_checkpoint(self.model, basename)
        self.optimizer.load_state_dict(checkpoint["Optimizer"])
        self.scheduler.load_state_dict(checkpoint["Scheduler"])
        self.start_epoch = checkpoint["Epoch"] + 1
        self.logger.load_checkpoint(checkpoint)

    def build_loss(self):
        """Implements CE or Dice and CE loss with deep supervision."""

        if self.args.loss_type == "CE":
            self.criterion = torch.nn.CrossEntropyLoss()
        elif self.args.loss_type == "DC_CE":
            self.criterion = DC_and_CE_loss(
                soft_dice_kwargs={
                    "batch_dice": False,
                    "smooth": 1e-5,
                    "do_bg": False,
                    "ddp": False,
                },
                ce_kwargs={},
                dice_class=MemoryEfficientSoftDiceLoss,
            )
        deep_supervision_scales = [
            list(i) for i in 1 / np.cumprod(np.vstack(self.args.unet_strides), axis=0)
        ][:-1]
        self.deep_supervision_transform = DownsampleSegForDSTransform(deep_supervision_scales)
        weights = np.array([1 / (2**i) for i in range(len(deep_supervision_scales))])
        weights[-1] = 0
        weights = weights / weights.sum()
        self.criterion = DeepSupervisionWrapper(self.criterion, weights)
        self.criterion.to(self.device)

    def build_dataloaders(self):
        """Initializes train and val dataloaders with infinite sampling."""

        train_transforms = [
            ResizedRandomCrop(
                crop_size=self.args.crop_size,
                resize_size=self.args.resize_size,
            )
        ]

        dataset_kwargs = dict(
            input_path=self.args.input_path,
            modern_path=self.args.modern_path,
            labels_path=self.args.labels_path,
            transform_list=train_transforms,
        )

        all_sheets = self.split_config.get("all", None)
        split_config = self.split_config
        if self.args.fold_number is not None:
            split_config = self.split_config[f"fold{self.args.fold_number}"]

        if "val_seed" in split_config:
            test_split = split_config.get("test", [])
            train_val_set = SegmentationDatasetTrain(
                **dataset_kwargs, include_sheets=all_sheets, exclude_sheets=test_split
            )
            l_train = round(0.8 * len(train_val_set))
            l_val = len(train_val_set) - l_train
            train_set, val_set = torch.utils.data.random_split(
                train_val_set,
                [l_train, l_val],
                generator=torch.Generator().manual_seed(split_config["val_seed"]),
            )
        else:
            val_split = split_config.get("val", [])
            test_split = split_config.get("test", [])
            train_set = SegmentationDatasetTrain(
                **dataset_kwargs, include_sheets=all_sheets, exclude_sheets=val_split + test_split
            )
            val_set = SegmentationDatasetTrain(**dataset_kwargs, include_sheets=val_split)

        self.train_dataloader = iter(
            DataLoader(
                dataset=train_set,
                batch_size=self.args.batch_size,
                drop_last=True,
                sampler=InfiniteSampler(len(train_set)),
            )
        )
        self.val_dataloader = iter(
            DataLoader(
                dataset=val_set,
                batch_size=self.args.batch_size,
                drop_last=True,
                sampler=InfiniteSampler(len(val_set)),
            )
        )

    def validate(self) -> bool:
        """Returns whether a new best model checkpoint should be saved."""

        self.model.eval()
        with torch.no_grad():
            for _ in tqdm(range(self.args.val_iters_per_epoch), desc="Eval", leave=False):
                batch, _ = next(self.val_dataloader)
                pred_batch = self.predict(batch)
                pred = pred_batch["pred"]
                labels = pred_batch["labels"]
                loss = self.criterion(pred, labels)
                self.logger.log_iteration("val", pred_batch, loss)
            store_model = self.logger.log_epoch("val")
        return store_model

    def train(self):
        for epoch in tqdm(range(self.start_epoch, self.args.n_epochs), desc="Epoch"):
            self.epoch = epoch
            self.scheduler.step(epoch)
            self.model.train()
            for _ in tqdm(range(self.args.train_iters_per_epoch), leave=False):
                batch, _ = next(self.train_dataloader)
                self.optimizer.zero_grad(set_to_none=True)
                pred_batch = self.predict(batch)
                loss = self.criterion(pred_batch["pred"], pred_batch["labels"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 12)
                self.optimizer.step()
                self.logger.log_iteration("train", pred_batch, loss)
            self.logger.log_epoch("train")
            store_model = self.validate()
            if store_model:
                self.store_checkpoint("best")
            if (epoch + 1) % self.args.save_epoch_freq == 0:
                self.store_checkpoint(str(epoch + 1))
            self.store_checkpoint("latest")
        self.store_checkpoint("final")


if __name__ == "__main__":
    args = argparser()

    if args.phase == "train":
        if args.seed is not None:
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            random.seed(args.seed)
            np.random.seed(args.seed)

        trainer = SegmentationTrainer(args)
        trainer.train()
    elif args.phase == "test":
        tester = SegmentationTester(args)

        # Predict with a different model on each fold
        if args.cross_val:
            tester.test_cross_val(args.num_folds)

        # Average the predictions of an ensemble of per-fold models
        elif args.test_with_average:
            tester.test_model_average(args.num_folds)

        # Predict with a single model
        else:
            tester.test()
