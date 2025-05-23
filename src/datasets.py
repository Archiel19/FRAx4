import os
import warnings
from abc import ABC
from functools import partial
from typing import Iterator, Union

import torch
import torchvision.transforms as v2
import torchvision.transforms.functional as F
from PIL import Image
from PIL.Image import Image as PILImage
from torch.utils.data import Dataset, IterableDataset
from transforms import SameTransform, ToTensorGeneric


def retrieve_image_paths(
    path: str,
    include_sheets: list[str] = None,
    exclude_sheets: list[str] = None,
    extensions: tuple[str] = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".tif", ".tiff"),
) -> list[str]:
    """Returns all the image paths found in a directory, recursing through subdirectories.

    Specific to FRAx4: provides options for including or excluding specific map sheets.

    Args:
        path (str): path to a directory or to a single image. Single images are not filtered.
        include_sheets (list[str], optional): names of the map sheets to include.
            Defaults to None (include all).
        exclude_sheets (list[str], optional): names of the maps sheets to exclude.
            Defaults to None (do not exclude any).
        extensions (tuple[str], optional): only images with these extensions will be included (case-insensitive).
            Defaults to (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".tif", ".tiff").

    Returns:
        list[str]: sorted list of filtered image paths.
    """

    if include_sheets is not None:
        include_sheets = set(include_sheets)
    if exclude_sheets is not None:
        exclude_sheets = set(exclude_sheets)

    def include(filename: str) -> bool:
        if not filename.lower().endswith(extensions):
            return False
        sheet_name = filename.split("_")[0]
        in_include = sheet_name in include_sheets if include_sheets is not None else True
        not_in_exclude = sheet_name not in exclude_sheets if exclude_sheets is not None else True
        return in_include and not_in_exclude

    if os.path.isfile(path):  # Does not apply filters
        return [os.path.abspath(path)]
    all_paths = []
    for dirpath, _, filenames in os.walk(path):
        new_paths = [os.path.join(dirpath, f) for f in filenames if include(f)]
        all_paths.extend(new_paths)
    return sorted(all_paths)


class SegmentationDataset(ABC):
    """Stores common functionality for reading the dataset and initializing data transforms.

    Map images should be in RGB or RGBA format.
    Labels should be single-channel images containing values in [0, num_classes).
    """

    def __init__(
        self,
        input_path: str,
        labels_path: str,
        modern_path: str,
        transform_list: list[SameTransform] = None,
        include_sheets: list[str] = None,
        exclude_sheets: list[str] = None,
    ):
        """Initializes image and label paths and data transforms.

        Args:
            input_path (str): path to input map image or directory.
            labels_path (str): path to map labels image or directory.
            modern_path (str): path to modern map image or directory.
            transform_list (list[SameTransform], optional): sequence of transforms
                that should be applied to the input, labels and modern maps. A
                final tensor conversion transform is appended automatically.
                Defaults to None.
            include_sheets (list[str], optional): names of the map sheets to include.
                Defaults to None (include all).
            exclude_sheets (list[str], optional): names of the map sheets to exclude.
                Defaults to None (do not exclude any).

        Raises:
            Exception: if no input images are found.
        """
        retrieve_paths_func = partial(
            retrieve_image_paths,
            include_sheets=include_sheets,
            exclude_sheets=exclude_sheets,
        )
        self.in_paths = retrieve_paths_func(input_path)
        self.label_paths = []
        if labels_path is not None:
            self.label_paths = retrieve_paths_func(labels_path)

        self.modern_paths = []
        if modern_path is not None:
            self.modern_paths = retrieve_paths_func(modern_path)

        if not len(self.in_paths):
            raise Exception(
                f"No input files were retrieved from {input_path} with "
                f"include_sheets={include_sheets} and exclude_sheets={exclude_sheets}"
            )
        if len(self.label_paths) > 0:
            if len(self.in_paths) != len(self.label_paths):
                warnings.warn(
                    f"Number of input and label images should be the same, "
                    f"but is {len(self.in_paths)} and {len(self.label_paths)}. "
                    f"Labels will be ignored.",
                    stacklevel=2,
                )
                self.label_paths = []
        else:
            warnings.warn("No ground truth found!", stacklevel=2)
        if len(self.modern_paths) > 0:
            if len(self.in_paths) != len(self.modern_paths):
                warnings.warn(
                    f"Number of input and modern images should be the same, but "
                    f"is {len(self.in_paths)} and {len(self.modern_paths)}. "
                    f"Modern images will be ignored.",
                    stacklevel=2,
                )
                self.modern_paths = []
        if transform_list is None:
            transform_list = []
        self.transform = v2.Compose(transform_list + [ToTensorGeneric()])


class SegmentationDatasetTrain(SegmentationDataset, Dataset):
    """Standard PyTorch map-style dataset.

    Each sample is a dictionary of tensors containing:
    - an input map image
    - the image labels (if available)
    - an aligned modern map image (if available)
    and a sample name.
    """

    def __init__(
        self,
        input_path: str,
        labels_path: str,
        modern_path: str,
        transform_list: list[SameTransform] = None,
        include_sheets: list[str] = None,
        exclude_sheets: list[str] = None,
    ):
        super().__init__(
            input_path=input_path,
            labels_path=labels_path,
            modern_path=modern_path,
            transform_list=transform_list,
            include_sheets=include_sheets,
            exclude_sheets=exclude_sheets,
        )
        if not self.label_paths:
            raise Exception("Cannot train without ground truth labels.")
        print(f"Dataset: {self.__len__()} images in total")

    def __len__(self) -> int:
        return len(self.in_paths)

    def __getitem__(self, item: int) -> tuple[dict[str, torch.Tensor], str]:
        item_name = os.path.splitext(os.path.basename(self.in_paths[item]))[0]
        out = dict()
        out["image"] = Image.open(self.in_paths[item]).convert("RGB")
        out["labels"] = Image.open(self.label_paths[item])
        if self.modern_paths:
            out["modern"] = Image.open(self.modern_paths[item]).convert("RGB")

        out = self.transform(out)
        return out, item_name


class SegmentationDatasetTest(SegmentationDataset, IterableDataset):
    """Iterable dataset that subdivides each image into patches.

    Dynamically generates patches of the same size covering each image without
    overlaps (except on image edges), in a sliding-window-like fashion.

    Each sample is a dictionary of tensors containing:
    - an input map image
    - the image labels (if available)
    - an aligned modern map image (if available)
    and a sample name.
    """

    def __init__(
        self,
        input_path: str,
        labels_path: str,
        modern_path: str,
        patch_size: int,
        transform_list: list[SameTransform] = None,
        include_sheets: list[str] = None,
        exclude_sheets: list[str] = None,
    ):
        """
        Args:
            patch_size (int): size of the sliding window used to subdivide an
                image into patches.
        """

        super().__init__(
            input_path=input_path,
            labels_path=labels_path,
            modern_path=modern_path,
            transform_list=transform_list,
            include_sheets=include_sheets,
            exclude_sheets=exclude_sheets,
        )
        self.patch_size = patch_size

        # To reconstruct tiles from patches
        self.patch_limits = []
        self.pred_batches = []

    def store_pred_batch(
        self, batch: dict[str, torch.Tensor]
    ) -> Union[None, dict[str, torch.Tensor]]:
        """Accumulates patches until a full image can be reconstructed.

        This method is necessary to reconstruct full images from model predictions.
        The remaining elements of the batch are also accumulated in this manner
        for consistency.

        Args:
            batch (dict[str, torch.Tensor]): data batch, including data generated
                by the models (predicted labels, fake map images).

        Returns:
            Union[None, dict[str, torch.Tensor]]: images reconstructed from the patches,
                or None if not all patches have been stored yet.
        """

        for key in batch:
            batch[key] = batch[key].squeeze(dim=0)
        self.pred_batches.append(batch)
        if len(self.pred_batches) == len(self.patch_limits):
            full_images = self._reconstruct_images()
            self.pred_batches = []
            return full_images
        return None

    def _reconstruct_images(self) -> dict[str, torch.Tensor]:
        """Reconstructs full images from the patches stored internally.

        Does not undo transforms other than resizing.

        Returns:
            dict[str, torch.Tensor]: batch of full, reconstructed images.
        """

        full_images = dict()
        w, h = self.patch_limits[-1][2], self.patch_limits[-1][3]
        original_size = (self.patch_size, self.patch_size)
        for batch, limits in zip(self.pred_batches, self.patch_limits):
            left, upper, right, lower = limits
            for key, patch in batch.items():
                c = patch.shape[-3]
                if key not in full_images:
                    full_images[key] = torch.zeros((c, h, w)).to(patch.device)
                interpolation = (
                    v2.InterpolationMode.NEAREST_EXACT if c == 1 else v2.InterpolationMode.BILINEAR
                )
                resized = F.resize(patch, original_size, interpolation)
                full_images[key][:, upper:lower, left:right] = resized
        return full_images

    def _compute_patch_limits(self, image: PILImage) -> list[tuple[int]]:
        """Computes the pixel coordinates of the patches the image will be subdivided into.

        Args:
            image (PILImage): input image.

        Returns:
            list[tuple[int]]: pixel coordinates of each patch within the image.
        """

        w, h = image.size
        size = self.patch_size
        Ny = (h + size - 1) // size
        Nx = (w + size - 1) // size
        patch_limits = []
        for i in range(Ny):
            for j in range(Nx):
                right = min((j + 1) * size, w)
                lower = min((i + 1) * size, h)
                left = right - size if right == w else j * size
                upper = lower - size if lower == h else i * size
                patch_limits.append((left, upper, right, lower))
        return patch_limits

    def __iter__(self) -> Iterator[tuple[dict[str, torch.Tensor], str]]:
        for item, in_path in enumerate(self.in_paths):
            patch_name = os.path.splitext(os.path.basename(in_path))[0]
            full_images = dict()
            full_images["image"] = Image.open(in_path).convert("RGB")
            if self.label_paths:
                full_images["labels"] = Image.open(self.label_paths[item])
            if self.modern_paths:
                full_images["modern"] = Image.open(self.modern_paths[item]).convert("RGB")
            self.patch_limits = self._compute_patch_limits(full_images["image"])
            for limits in self.patch_limits:
                out = dict()
                for key, full_image in full_images.items():
                    out[key] = full_image.crop(limits)
                out = self.transform(out)
                for key in out:
                    out[key] = out[key][None, ...]  # Add batch dimension
                yield out, patch_name


class InfiniteSampler:
    """
    Generates an infinite stream of shuffled indices for a dataset.

    Indices are shuffled again after the whole dataset has been traversed.
    """

    def __init__(self, dataset_size: int):
        self.dataset_size = dataset_size

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        while True:
            yield from torch.randperm(self.dataset_size, generator=g)
