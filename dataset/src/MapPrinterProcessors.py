from abc import ABC, abstractmethod
from typing import Optional, Tuple

import cv2
import numpy as np


class Operation(ABC):
    """Abstract processing operation class to be used with MapPrinter.

    Processing operations are applied to the raw binary labels for each segmentation
    subclass while merging them into a final label image.
    """

    @abstractmethod
    def pre(self, img: np.array) -> np.array:
        """Processes the binary label before layering it onto the final image.

        Args:
            img (np.array): raw binary label.

        Returns:
            np.array: processed binary label.
        """
        pass

    @abstractmethod
    def post(self, img: np.array) -> Tuple[np.array, Optional[int], Optional[Tuple]]:
        """Processes the binary label before layering it again, with a different color or value.

        Currently only used for DilateWithBorder.

        Args:
            img (np.array): raw binary label.

        Returns:
            Tuple[np.array, Optional[int], Optional[Tuple]]:
                -   processed binary label.
                -   label value for second layering.
                        If None, the merged encoded label image will not be modified.
                -   color for second layering.
                        If None, the merged colored label image will not be modified.
        """
        pass


class Identity(Operation):
    def pre(self, img: np.array) -> np.array:
        return img

    def post(self, img: np.array) -> Tuple[np.array, Optional[int], Optional[Tuple]]:
        return img, None, None


class DilateWithBorder(Identity):
    def __init__(self, kernel_width: int, border_width: int, fill_color: Tuple):
        """Dilates the binary label and then erodes it to make a border.

        Creates a border in the merged colored labels only. Encoded labels are
        only affected by the dilation.

        The operation is implemented via a double layering process. First,
        the binary label is dilated and layered on the merged image with the
        default color. Then, the dilated label is eroded and layered again with
        fill_color.

        Args:
            kernel_width (int): kernel width for dilation.
            border_width (int): kernel width for border erosion after dilation.
            fill_color (Tuple): color to fill with inside the border.
        """
        self.dilate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_width, kernel_width)
        )
        self.border_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (border_width, border_width)
        )
        self.fill_color = fill_color

    def pre(self, img: np.array) -> np.array:
        return cv2.dilate(img, self.dilate_kernel)

    def post(self, img: np.array) -> Tuple[np.array, Optional[int], Optional[Tuple]]:
        return cv2.erode(img, self.border_kernel), None, self.fill_color


class KernelOperation(Identity):
    def __init__(self, kernel_width: int):
        """Generic morphological operation that requires a kernel.

        Kernel is always an ellipse.

        Args:
            kernel_width (int): kernel width.
        """
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_width, kernel_width)
        )


class Open(KernelOperation):
    def pre(self, img: np.array) -> np.array:
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, self.kernel)


class Close(KernelOperation):
    def pre(self, img: np.array) -> np.array:
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, self.kernel)


class Erode(KernelOperation):
    def pre(self, img: np.array) -> np.array:
        return cv2.erode(img, self.kernel)


class Dilate(KernelOperation):
    def pre(self, img: np.array) -> np.array:
        return cv2.dilate(img, self.kernel)
