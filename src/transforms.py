from abc import ABC, abstractmethod
from typing import List, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as v2
import torchvision.transforms.functional as F
from PIL import Image
from PIL.Image import Image as PILImage


class DownsampleSegForDSTransform:
    """Adapted from https://github.com/MIC-DKFZ/batchgeneratorsv2.git.

    Original implementation in batchgeneratorsv2/transforms/utils/deep_supervision_downsampling.py.
    """

    def __init__(self, ds_scales: Union[List, Tuple]):
        super().__init__()
        self.ds_scales = ds_scales

    def __call__(self, segmentation: torch.Tensor) -> List[torch.Tensor]:
        results = []
        for s in self.ds_scales:
            if not isinstance(s, (tuple, list)):
                s = [s] * (segmentation.ndim - 2)
            else:
                assert len(s) == segmentation.ndim - 2

            if all([i == 1 for i in s]):
                results.append(segmentation)
            else:
                new_shape = [round(i * j) for i, j in zip(segmentation.shape[2:], s)]
                new_batch = torch.nn.functional.interpolate(
                    segmentation.float(), new_shape, mode="nearest-exact"
                ).to(segmentation.dtype)
                results.append(new_batch)
        return results

    def __repr__(self):
        ret_str = (
            str(type(self).__name__)
            + "( "
            + ", ".join([key + " = " + repr(val) for key, val in self.__dict__.items()])
            + " )"
        )
        return ret_str


class SameTransform(torch.nn.Module, ABC):
    """Applies the same transform to a dictionary of batches.

    E.g. historical map batch, modern map batch, and label batch.
    """

    def __init__(self):
        """Initializes the parameters of the transform."""
        super().__init__()

    @abstractmethod
    def _compute_batch_params(self, img: Union[PILImage, torch.Tensor]):
        """Computes transform parameters that depend on characteristics common to all batches."""
        pass

    @abstractmethod
    def _process_image(self, img: Union[PILImage, torch.Tensor]):
        """Processes a single image or tensor."""
        pass

    def __call__(
        self, image_dict: dict[str, Union[PILImage, torch.Tensor]]
    ) -> dict[str, Union[PILImage, torch.Tensor]]:
        init = False
        for key, image in image_dict.items():
            if not init:
                self._compute_batch_params(image)
                init = True
            image_dict[key] = self._process_image(image)
        return image_dict


class ResizedRandomCrop(SameTransform):
    def __init__(self, crop_size: int, resize_size: int):
        super().__init__()
        self.crop_size = crop_size
        self.resize_size = resize_size
        self.crop_params = None

    def _compute_batch_params(self, img: PILImage):
        i, j, h, w = v2.RandomCrop.get_params(img, output_size=(self.crop_size, self.crop_size))
        self.crop_params = (i, j, i + h, j + w)

    def _process_image(self, img: PILImage) -> PILImage:
        mode = Image.Resampling.NEAREST if img.mode == "L" else Image.Resampling.BILINEAR
        return img.crop(self.crop_params).resize((self.resize_size, self.resize_size), mode)


class Resize(SameTransform):
    def __init__(self, resize_size: int):
        super().__init__()
        self.resize_size = resize_size

    def _compute_batch_params(self, img: PILImage):
        pass

    def _process_image(self, img: PILImage) -> PILImage:
        mode = Image.Resampling.NEAREST if img.mode == "L" else Image.Resampling.BILINEAR
        return img.resize((self.resize_size, self.resize_size), mode)


class ToTensorGeneric(SameTransform):
    """Converts a PIL image into a tensor, avoiding range conversion to [0.0, 1.0] for labels."""

    def _compute_batch_params(self, img: PILImage):
        pass

    def _process_image(self, img: PILImage) -> torch.Tensor:
        if img.mode == "L":
            return torch.from_numpy(np.array(img))[None, ...]
        return F.to_tensor(img)


class CropToMultiple(SameTransform):
    """Crops the dimensions of an image down to the nearest multiple of a given number."""

    def __init__(self, num: int = 16):
        super().__init__()
        self.num = num

    def _compute_batch_params(self, img: PILImage):
        pass

    def _process_image(self, img: PILImage) -> PILImage:
        w, h = img.size
        w, h = (w // self.num) * self.num, (h // self.num) * self.num
        return v2.CenterCrop((h, w))(img)
