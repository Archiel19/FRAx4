from collections import namedtuple
from typing import List, Tuple

# Map horizontal and vertical extent coordinates, in CRS units
Extent = namedtuple("Extent", "xmin ymin xmax ymax")

M_TO_MM = 1000
INCH_TO_MM = 25.4


def coord_to_pix(length_coord: float, scale: float, ppi: int) -> int:
    return round(length_coord * M_TO_MM / scale / INCH_TO_MM * ppi)


def pix_to_coord(length_px: int, scale: float, ppi: int) -> float:
    return length_px / ppi * INCH_TO_MM / M_TO_MM * scale


def get_extent(coordinates: List[Tuple[float]], outer: bool) -> Extent:
    """Converts the vertex coordinates of a map sheet into a horizontal and vertical extent.

    Map sheet polygons are slightly irregular quadrilaterals. For each polygon,
    this function extracts the xmin, ymin, xmax, ymax coordinates of a rectangle
    inscribed in the map sheet and parallel to the equator. If "outer" is True, 
    returns a rectangle that inscribes the map sheet instead.

    Args:
        coordinates (List[Tuple[float]]): coordinates of the points defining the
            edges of the map sheet.
        outer (bool): if True, returns a rectangle that inscribes the sheet,
            otherwise returns a rectangle inscribed in the sheet.

    Returns:
        Extent: xmin, ymin, xmax ymax of a rectangle inscribed in the map sheet
            and parallel to the equator.
    """

    def get_inner_bounds(ordered_coords: List[float]) -> Tuple[float, float]:
        """For a list of between two and four coordinates along one axis,
        select the two that delimit the inner extent of the map sheet.

        Some examples are illustrated below, for coordinates along the x axis.

        Two distinct x coordinates:
                x0-----x1
                |       |
                x0-----x1
        Return (x0, x1)

        Four distinct x coordinates:
                x0-----x3
                 \     /
                 x1---x2
        Return (x1, x2)

        Three distinct x coordinates:
                x0-----x2
                 \      |
                 x1----x2
        Return (x1, x2)

        Args:
            ordered_coords (List[float]): ordered and deduplicated map sheet vertex
                coordinates along one axis only (x or y).

        Returns:
            Tuple[float, float]: coordinates of the inner extent of the map sheet
                along one axis only (x or y).
        """
        if len(ordered_coords) == 2:
            return ordered_coords[0], ordered_coords[-1]
        elif len(ordered_coords) == 4:
            return ordered_coords[1], ordered_coords[-2]
        else:  # Length 3
            diff_left = ordered_coords[1] - ordered_coords[0]
            diff_right = ordered_coords[2] - ordered_coords[1]
            if diff_left > diff_right:
                return ordered_coords[0], ordered_coords[1]
            return ordered_coords[1], ordered_coords[2]
        
    def get_outer_bounds(ordered_coords: List[float]) -> Tuple[float, float]:
        """For a list of between two and four coordinates along one axis,
        select the two that delimit the outer extent of the map sheet.

        Args:
            ordered_coords (List[float]): ordered and deduplicated map sheet vertex
                coordinates along one axis only (x or y).

        Returns:
            Tuple[float, float]: coordinates of the outer extent of the map sheet
                along one axis only (x or y).
        """
        return ordered_coords[0], ordered_coords[-1]

    x_only = sorted(set(coord[0] for coord in coordinates))
    y_only = sorted(set(coord[1] for coord in coordinates))
    if outer:
        xmin, xmax = get_outer_bounds(x_only)
        ymin, ymax = get_outer_bounds(y_only)
    else:
        xmin, xmax = get_inner_bounds(x_only)
        ymin, ymax = get_inner_bounds(y_only)
    return Extent(xmin, ymin, xmax, ymax)


def subdivide_extent(extent: Extent, min_side_m: float) -> Tuple[List[Extent], int, int]:
    """Subdivides the vertical and horizontal extent of a map sheet into tiles.

    Args:
        extent (Extent): vertical and horizontal extent of a map sheet.
        min_side_m (float): minimum tile side in meters.

    Returns:
        Tuple[List[Extent], int, int]:
            -   tile extent list.
            -   number of horizontal subdivisions.
            -   number of vertical subdivisions.
    """

    w, h = extent.xmax - extent.xmin, extent.ymax - extent.ymin
    max_sub_x = int(w / min_side_m)
    max_sub_y = int(h / min_side_m)
    step_x = (extent.xmax - extent.xmin) / float(max_sub_x)
    step_y = (extent.ymax - extent.ymin) / float(max_sub_y)
    return (
        [
            Extent(
                extent.xmin + j * step_x,
                extent.ymin + i * step_y,
                extent.xmin + (j + 1) * step_x,
                extent.ymin + (i + 1) * step_y,
            )
            for i in reversed(range(max_sub_y))
            for j in range(max_sub_x)
        ],
        max_sub_x,
        max_sub_y,
    )
