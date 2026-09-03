"""Target-agnostic completion of a synchronized WiFi projection frame.

For a two-dimensional instantaneous velocity, a layout observes

    y = Q(x) v,

where the rows of ``Q`` are normalized bistatic Fresnel normals.  The
normalized weak-direction energy

    gamma(Q) = lambda_min(Q^T Q) / trace(Q^T Q)

is zero for a rank-one frame and approaches 1/2 for an isotropic frame.
This module uses only Tx/Rx coordinates and a coarse sensing region to
determine whether all configured source layouts are projection deficient.
When they are, it selects one same-event sublayout from the already recorded
source receiver pool that maximizes the missing weak-direction support.

No target CSI, target label, target receiver coordinate, user location, or
user orientation is read.  The result is therefore a source experimental
support operation rather than target-domain model selection.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from research.geometry import RX_COORDS, TX_COORD


@dataclass(frozen=True)
class LayoutFrameScore:
    layout: tuple[int, ...]
    mean_observability: float
    worst_observability: float
    p10_observability: float
    is_base: bool


@dataclass(frozen=True)
class ProjectionFrameCompletion:
    base_layouts: tuple[tuple[int, ...], ...]
    receiver_pool: tuple[int, ...]
    base_best_mean_observability: float
    support_deficient: bool
    incremental_observability_gain: float
    recommended_layout: tuple[int, ...] | None
    ranked_layouts: tuple[LayoutFrameScore, ...]
    uses_target_data: bool = False

    def to_dict(self) -> dict:
        result = asdict(self)
        result["base_layouts"] = [list(layout) for layout in self.base_layouts]
        result["receiver_pool"] = list(self.receiver_pool)
        result["recommended_layout"] = (
            list(self.recommended_layout)
            if self.recommended_layout is not None
            else None
        )
        result["ranked_layouts"] = [
            {
                **asdict(row),
                "layout": list(row.layout),
            }
            for row in self.ranked_layouts
        ]
        return result


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _sensing_grid(
    sensing_box: Sequence[float],
    grid_size: int,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = (float(value) for value in sensing_box)
    xs = np.linspace(xmin, xmax, int(grid_size))
    ys = np.linspace(ymin, ymax, int(grid_size))
    return np.asarray(list(itertools.product(xs, ys)), dtype=np.float64)


def layout_observability_signature(
    layout: Sequence[int],
    *,
    sensing_box: Sequence[float] = (-1.5, -0.5, -1.5, -0.5),
    grid_size: int = 7,
    tx_coord: Sequence[float] | np.ndarray = TX_COORD,
    rx_coords: Mapping[int, Sequence[float] | np.ndarray] = RX_COORDS,
) -> np.ndarray:
    """Return ``lambda_min / trace`` over a continuous position quadrature."""
    tx = np.asarray(tx_coord, dtype=np.float64)
    positions = _sensing_grid(sensing_box, grid_size)
    signature: list[float] = []
    for position in positions:
        rows = []
        for receiver_id in layout:
            rx = np.asarray(rx_coords[int(receiver_id)], dtype=np.float64)
            # Overall Doppler sign and wavelength cancel in Q^T Q.
            normal = _unit(position - tx) + _unit(position - rx)
            rows.append(_unit(normal))
        matrix = np.stack(rows, axis=0)
        eigenvalues = np.linalg.eigvalsh(matrix.T @ matrix)
        signature.append(
            float(eigenvalues[0] / max(float(eigenvalues.sum()), 1e-12))
        )
    return np.asarray(signature, dtype=np.float64)


def select_projection_frame_completion(
    base_layouts: Iterable[Sequence[int]],
    *,
    candidate_receivers: Iterable[int] | None = None,
    sensing_box: Sequence[float] = (-1.5, -0.5, -1.5, -0.5),
    grid_size: int = 7,
    deficiency_threshold: float = 0.10,
    minimum_support_gain: float = 0.05,
    tx_coord: Sequence[float] | np.ndarray = TX_COORD,
    rx_coords: Mapping[int, Sequence[float] | np.ndarray] = RX_COORDS,
) -> ProjectionFrameCompletion:
    """Select at most one D-optimal source-only frame completion.

    The gate is deliberately conservative: a new layout is introduced only
    when *every* configured source layout lies below the observability
    threshold.  Thus an already full-rank source experiment is unchanged.
    """
    base = tuple(tuple(int(value) for value in layout) for layout in base_layouts)
    if not base:
        raise ValueError("At least one base source layout is required.")
    layout_size = len(base[0])
    if layout_size < 2 or any(len(layout) != layout_size for layout in base):
        raise ValueError("All source layouts must have one common size >= 2.")
    receiver_pool = tuple(
        sorted(
            set(
                int(value)
                for value in (
                    candidate_receivers
                    if candidate_receivers is not None
                    else itertools.chain.from_iterable(base)
                )
            )
        )
    )
    if len(receiver_pool) < layout_size:
        raise ValueError("Receiver pool is smaller than the source layout size.")
    unknown = sorted(set(receiver_pool) - set(int(key) for key in rx_coords))
    if unknown:
        raise ValueError(f"Missing coordinates for receivers: {unknown}")

    rows: list[LayoutFrameScore] = []
    base_set = set(base)
    for layout in itertools.combinations(receiver_pool, layout_size):
        signature = layout_observability_signature(
            layout,
            sensing_box=sensing_box,
            grid_size=grid_size,
            tx_coord=tx_coord,
            rx_coords=rx_coords,
        )
        rows.append(
            LayoutFrameScore(
                layout=layout,
                mean_observability=float(signature.mean()),
                worst_observability=float(signature.min()),
                p10_observability=float(np.quantile(signature, 0.10)),
                is_base=layout in base_set,
            )
        )
    ranked = tuple(
        sorted(rows, key=lambda row: row.mean_observability, reverse=True)
    )
    base_best = max(row.mean_observability for row in rows if row.is_base)
    candidate = next((row for row in ranked if not row.is_base), None)
    gain = (
        candidate.mean_observability - base_best
        if candidate is not None
        else 0.0
    )
    deficient = base_best < float(deficiency_threshold)
    # A relative gain is not a completion when the best available frame is
    # still itself projection deficient.  This matters for receiver pools
    # concentrated on one side of the sensing region: combining the two most
    # separated receivers may improve gamma while still leaving the inverse
    # problem effectively rank one.
    candidate_is_observable = bool(
        candidate is not None
        and candidate.mean_observability >= float(deficiency_threshold)
    )
    recommended = (
        candidate.layout
        if candidate is not None
        and deficient
        and candidate_is_observable
        and gain >= float(minimum_support_gain)
        else None
    )
    return ProjectionFrameCompletion(
        base_layouts=base,
        receiver_pool=receiver_pool,
        base_best_mean_observability=base_best,
        support_deficient=deficient,
        incremental_observability_gain=float(gain),
        recommended_layout=recommended,
        ranked_layouts=ranked,
    )
