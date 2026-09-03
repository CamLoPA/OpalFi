"""Shared loading for precomputed_ratio_dfs (.mat) inputs."""

import logging
import math
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from scipy.io import loadmat

from .preprocess import (
    to_pseudo_rgb_ap,
    to_pseudo_rgb_dfs,
    to_pseudo_rgb_sin_cos,
    postprocess_pseudo_rgb,
    dfs_scalar_to_single_channel,
)

ApFormat = Literal['legacy', 'sin_cos']
PrecomputedBranch = Literal['ap', 'dfs', 'both']
PRECOMPUTED_AP_MODES = ('pseudo_rgb', 'single')
PRECOMPUTED_AP_SINGLE_SOURCES = ('phase', 'amp_phase')
PRECOMPUTED_AMP_ROWS = 30
PRECOMPUTED_PHASE_ROWS = 30
PRECOMPUTED_DFS_ROW_START = 60
PRECOMPUTED_DFS_ROWS = 121
DEFAULT_PRECOMPUTED_AP_SIZE = (30, 224)
DEFAULT_PRECOMPUTED_DFS_SIZE = (121, 224)


def precomputed_sizes_from_config(config: dict) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return (ap_resnet_size, dfs_resnet_size) as (H, W) — final input to each ResNet branch."""
    ap_size = tuple(config.get('precomputed_ap_size', DEFAULT_PRECOMPUTED_AP_SIZE))
    dfs_size = tuple(config.get('precomputed_dfs_size', DEFAULT_PRECOMPUTED_DFS_SIZE))
    if len(ap_size) != 2 or len(dfs_size) != 2:
        raise ValueError('precomputed_ap_size and precomputed_dfs_size must be [H, W] lists.')
    return ap_size, dfs_size


def precomputed_dfs_rows_from_config(config: dict) -> int:
    """Rows read from mat for the DFS block (independent of precomputed_dfs_size height)."""
    return int(config.get('precomputed_dfs_rows', PRECOMPUTED_DFS_ROWS))


def resolve_ap_single_source(
    ap_output_size: tuple[int, int],
    single_source: Optional[str] = None,
) -> str:
    """How to build 2D AP map before resize when ap_mode='single'."""
    if single_source:
        if single_source not in PRECOMPUTED_AP_SINGLE_SOURCES:
            raise ValueError(
                f"Invalid precomputed_ap_single_source '{single_source}'. "
                f"Choose from {PRECOMPUTED_AP_SINGLE_SOURCES}."
            )
        return single_source
    if ap_output_size[0] == PRECOMPUTED_AMP_ROWS + PRECOMPUTED_PHASE_ROWS:
        return 'amp_phase'
    return 'phase'


def precomputed_dual_spatial(config: dict) -> bool:
    """True when AP and DFS branches use different spatial heights (separate batch tensors)."""
    if config.get('data_input_mode') != 'precomputed_ratio_dfs':
        return False
    if resolve_precomputed_branch(config) != 'both':
        return False
    ap_size, dfs_size = precomputed_sizes_from_config(config)
    return ap_size[0] != dfs_size[0] or ap_size[1] != dfs_size[1]


def resolve_precomputed_branch(config: dict) -> PrecomputedBranch:
    """Resolve AP/DFS branch from config (supports legacy precomputed_disable_dfs)."""
    if 'precomputed_branch' in config:
        branch = config['precomputed_branch']
        if branch not in ('ap', 'dfs', 'both'):
            raise ValueError(
                f"Invalid precomputed_branch '{branch}'. Choose 'ap', 'dfs', or 'both'."
            )
        return branch
    if config.get('precomputed_disable_dfs', False):
        return 'ap'
    return 'both'




def _load_mat_matrix(
    file_path: str,
    mat_var_name: str,
    min_rows: int = 61,
) -> Optional[torch.Tensor]:
    try:
        mat_data = loadmat(file_path)
        if mat_var_name not in mat_data:
            logging.error(f"Variable '{mat_var_name}' not found in {file_path}.")
            return None
        matrix_np = mat_data[mat_var_name]
    except NotImplementedError:
        # MATLAB v7.3 stores arrays in HDF5 with dimensions reversed relative
        # to MATLAB.  PerceptAlign preprocessing deliberately uses v7.3 because
        # its files also contain structured metadata.
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Reading MATLAB v7.3 precomputed files requires h5py."
            ) from exc
        with h5py.File(file_path, "r") as mat_file:
            if mat_var_name not in mat_file:
                logging.error(
                    f"Variable '{mat_var_name}' not found in {file_path}."
                )
                return None
            matrix_np = mat_file[mat_var_name][()]
        if matrix_np.ndim == 2:
            matrix_np = matrix_np.T
    if matrix_np.ndim != 2:
        logging.warning(f"Expected 2D matrix, got shape {matrix_np.shape} in {file_path}.")
    matrix_t = torch.from_numpy(matrix_np.astype('float32'))
    if torch.isnan(matrix_t).any() or torch.isinf(matrix_t).any():
        matrix_t = torch.nan_to_num(matrix_t, nan=0.0, posinf=1.0, neginf=0.0)
    if matrix_t.shape[0] < min_rows:
        logging.warning(
            f"Matrix has fewer than {min_rows} rows ({matrix_t.shape[0]}) in {file_path}. Skipping."
        )
        return None
    return matrix_t


def load_amp_phase_pair(
    file_path: str,
    mat_var_name: str = 'csiadata',
) -> Optional[torch.Tensor]:
    """Load amp + phase from precomputed mat -> (2, 30, T). Phase in [0, 1]."""
    try:
        matrix_t = _load_mat_matrix(file_path, mat_var_name)
        if matrix_t is None:
            return None
        if matrix_t.shape[0] < 60:
            logging.warning(f'Matrix has fewer than 60 rows in {file_path}. Skipping.')
            return None
        amp_t = matrix_t[:30, :]
        phase_t = matrix_t[30:60, :]
        return torch.stack([amp_t, phase_t], dim=0)
    except Exception as e:
        logging.error(f'Error loading amp/phase from {file_path}: {e}')
        return None


def _resize_map(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinear resize 2D (H, W) map to `size` (final spatial size for ResNet)."""
    if x.ndim != 2:
        raise ValueError(f'_resize_map expects 2D input (H, W), got shape {tuple(x.shape)}')
    h_target, w_target = size
    if x.shape[0] == h_target and x.shape[1] == w_target:
        return x
    return F.interpolate(
        x.unsqueeze(0).unsqueeze(0),
        size=size,
        mode='bilinear',
        align_corners=False,
    ).squeeze(0).squeeze(0)


def _extract_dfs_rows(
    matrix_t: torch.Tensor,
    dfs_rows: int,
    dfs_row_start: int = PRECOMPUTED_DFS_ROW_START,
) -> torch.Tensor:
    dfs_end = dfs_row_start + dfs_rows
    if matrix_t.shape[0] < dfs_end:
        raise ValueError(
            f'Matrix has {matrix_t.shape[0]} rows; need at least {dfs_end} for '
            f'{dfs_rows} DFS rows starting at row {dfs_row_start}.'
        )
    return matrix_t[dfs_row_start:dfs_end, :]


def build_ap_pseudo_rgb_from_tf_maps(
    amp_t: torch.Tensor,
    phase_t: torch.Tensor,
    ap_format: ApFormat = 'legacy',
    ap_third_channel: str = 'product',
    per_channel_normalize: bool = True,
    imagenet_normalize: bool = True,
    output_size=(30, 224),
) -> torch.Tensor:
    """Build AP pseudo-RGB from (30, T) amplitude and phase maps (phase in [0, 1]).

    Matches offline precomputed_ratio_dfs AP branch processing.
    """
    amp = _resize_map(amp_t, size=output_size)
    phase = _resize_map(phase_t, size=output_size)

    if ap_format == 'sin_cos':
        angle = phase_t * (2 * math.pi) - math.pi
        phase_sin = _resize_map(torch.sin(angle), size=output_size)
        phase_cos = _resize_map(torch.cos(angle), size=output_size)
        pseudo_ap = to_pseudo_rgb_sin_cos(
            amp, phase_sin, phase_cos, per_channel_normalize=per_channel_normalize
        )
    elif ap_format == 'legacy':
        pseudo_ap = to_pseudo_rgb_ap(
            amp, phase,
            third_channel=ap_third_channel,
            per_channel_normalize=per_channel_normalize,
        )
    else:
        raise ValueError(f"Unknown ap_format: {ap_format}")

    return postprocess_pseudo_rgb(
        pseudo_ap,
        per_channel_normalize=False,
        imagenet_normalize=imagenet_normalize,
    )


def _build_ap_single_channel(
    amp_t: torch.Tensor,
    phase_t: torch.Tensor,
    per_channel_normalize: bool = True,
    output_size=(30, 224),
    single_source: str = 'phase',
) -> torch.Tensor:
    """Build single-channel AP map and resize to output_size (H, W) for ResNet."""
    from .preprocess import normalize_tensor

    if single_source == 'amp_phase':
        amp, phase = amp_t, phase_t
        if per_channel_normalize:
            amp = normalize_tensor(amp)
            phase = normalize_tensor(phase)
        map2d = torch.cat([amp, phase], dim=0)
    elif single_source == 'phase':
        map2d = phase_t
        if per_channel_normalize:
            map2d = normalize_tensor(map2d)
    else:
        raise ValueError(f"Unknown AP single_source: {single_source}")

    return _resize_map(map2d, size=tuple(output_size)).unsqueeze(0)


def _build_ap_pseudo_rgb(
    amp_t: torch.Tensor,
    phase_t: torch.Tensor,
    ap_format: ApFormat,
    ap_third_channel: str,
    per_channel_normalize: bool,
    imagenet_normalize: bool,
    output_size=(30, 224),
) -> torch.Tensor:
    return build_ap_pseudo_rgb_from_tf_maps(
        amp_t, phase_t, ap_format, ap_third_channel,
        per_channel_normalize, imagenet_normalize,
        output_size=output_size,
    )


def _resize_rgb(rgb: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize (C, H, W) to `size` (final spatial size for ResNet)."""
    if rgb.ndim != 3 or rgb.shape[0] not in (1, 3):
        raise ValueError(f'Expected (1 or 3, H, W), got {tuple(rgb.shape)}')
    if rgb.shape[1] == size[0] and rgb.shape[2] == size[1]:
        return rgb
    return F.interpolate(
        rgb.unsqueeze(0),
        size=size,
        mode='bilinear',
        align_corners=False,
    ).squeeze(0)


def _build_dfs_pseudo_rgb(
    dfs_t: torch.Tensor,
    per_channel_normalize: bool,
    imagenet_normalize: bool,
    output_size=(121, 224),
    dfs_pseudo_rgb_mode: str = 'replicate',
    dfs_colormap: str = 'jet',
    dfs_log_scale: bool = False,
) -> torch.Tensor:
    if dfs_pseudo_rgb_mode == 'single':
        gray = dfs_scalar_to_single_channel(
            dfs_t,
            log_scale=dfs_log_scale,
            per_channel_normalize=per_channel_normalize,
        )
        return _resize_rgb(gray, size=output_size)

    if dfs_pseudo_rgb_mode == 'colormap':
        rgb = to_pseudo_rgb_dfs(
            dfs_t,
            mode='colormap',
            colormap=dfs_colormap,
            log_scale=dfs_log_scale,
        )
        rgb = _resize_rgb(rgb, size=output_size)
        return postprocess_pseudo_rgb(
            rgb,
            per_channel_normalize=False,
            imagenet_normalize=imagenet_normalize,
        )

    dfs = _resize_map(dfs_t, size=output_size)
    return postprocess_pseudo_rgb(
        to_pseudo_rgb_dfs(dfs, mode=dfs_pseudo_rgb_mode),
        per_channel_normalize=per_channel_normalize,
        imagenet_normalize=imagenet_normalize,
    )


def process_precomputed_ratio_dfs_matrix(
    matrix_t: torch.Tensor,
    ap_third_channel: str = 'product',
    ap_format: ApFormat = 'legacy',
    branch: PrecomputedBranch = 'both',
    per_channel_normalize: bool = True,
    imagenet_normalize: bool = True,
    ap_output_size=DEFAULT_PRECOMPUTED_AP_SIZE,
    dfs_output_size=DEFAULT_PRECOMPUTED_DFS_SIZE,
    dfs_source_rows: int = PRECOMPUTED_DFS_ROWS,
    dfs_row_start: int = PRECOMPUTED_DFS_ROW_START,
    amp_rows: int = PRECOMPUTED_AMP_ROWS,
    phase_rows: int = PRECOMPUTED_PHASE_ROWS,
    phase_row_start: Optional[int] = None,
    ap_mode: str = 'pseudo_rgb',
    ap_single_source: Optional[str] = None,
    dfs_pseudo_rgb_mode: str = 'replicate',
    dfs_colormap: str = 'jet',
    dfs_log_scale: bool = False,
):
    """Process raw mat matrix into tensors for ResNet.

    The default layout is rows 0-29 amplitude, 30-59 phase and 60-180
    DFS.  ``amp_rows``/``phase_rows`` and the row starts make the same loader
    usable for 57-subcarrier PerceptAlign matrices without discarding carriers.

    branch:
        'ap'   -> AP only (3 or 1 ch)
        'dfs'  -> DFS only (3 or 1 ch)
        'both' -> (ap_tensor, dfs_tensor) when spatial sizes differ
    """
    ap_size = tuple(ap_output_size)
    dfs_size = tuple(dfs_output_size)
    single_source = resolve_ap_single_source(ap_size, ap_single_source)

    if branch == 'dfs':
        dfs_t = _extract_dfs_rows(matrix_t, dfs_source_rows, dfs_row_start)
        return _build_dfs_pseudo_rgb(
            dfs_t,
            per_channel_normalize,
            imagenet_normalize,
            output_size=dfs_size,
            dfs_pseudo_rgb_mode=dfs_pseudo_rgb_mode,
            dfs_colormap=dfs_colormap,
            dfs_log_scale=dfs_log_scale,
        )
    amp_rows = int(amp_rows)
    phase_rows = int(phase_rows)
    if phase_row_start is None:
        phase_row_start = amp_rows
    phase_row_start = int(phase_row_start)
    amp_t = matrix_t[:amp_rows, :]
    phase_t = matrix_t[phase_row_start:phase_row_start + phase_rows, :]
    if ap_mode == 'single':
        ap_map = _build_ap_single_channel(
            amp_t,
            phase_t,
            per_channel_normalize=per_channel_normalize,
            output_size=ap_size,
            single_source=single_source,
        )
    else:
        ap_map = _build_ap_pseudo_rgb(
            amp_t, phase_t, ap_format, ap_third_channel,
            per_channel_normalize, imagenet_normalize,
            output_size=ap_size,
        )

    if branch == 'ap':
        return ap_map

    dfs_t = _extract_dfs_rows(matrix_t, dfs_source_rows, dfs_row_start)
    pseudo_dfs = _build_dfs_pseudo_rgb(
        dfs_t,
        per_channel_normalize,
        imagenet_normalize,
        output_size=dfs_size,
        dfs_pseudo_rgb_mode=dfs_pseudo_rgb_mode,
        dfs_colormap=dfs_colormap,
        dfs_log_scale=dfs_log_scale,
    )
    if ap_size == dfs_size:
        return torch.cat([ap_map, pseudo_dfs], dim=0)
    return ap_map, pseudo_dfs


def precomputed_ap_channels(ap_mode: str) -> int:
    return 1 if ap_mode == 'single' else 3


def load_precomputed_ratio_dfs_pair(
    file_path: str,
    mat_var_name: str = 'csiadata',
    ap_third_channel: str = 'product',
    ap_format: ApFormat = 'legacy',
    branch: PrecomputedBranch = 'both',
    per_channel_normalize: bool = True,
    imagenet_normalize: bool = True,
    ap_mode: str = 'pseudo_rgb',
    ap_output_size=DEFAULT_PRECOMPUTED_AP_SIZE,
    dfs_output_size=DEFAULT_PRECOMPUTED_DFS_SIZE,
    dfs_source_rows: int = PRECOMPUTED_DFS_ROWS,
    dfs_row_start: int = PRECOMPUTED_DFS_ROW_START,
    amp_rows: int = PRECOMPUTED_AMP_ROWS,
    phase_rows: int = PRECOMPUTED_PHASE_ROWS,
    phase_row_start: Optional[int] = None,
    ap_single_source: Optional[str] = None,
    dfs_pseudo_rgb_mode: str = 'replicate',
    dfs_colormap: str = 'jet',
    dfs_log_scale: bool = False,
) -> Optional[torch.Tensor]:
    """Load one antenna-pair .mat file and return tensor(s) for ResNet."""
    try:
        dfs_source_rows = int(dfs_source_rows)
        amp_rows = int(amp_rows)
        phase_rows = int(phase_rows)
        if phase_row_start is None:
            phase_row_start = amp_rows
        phase_row_start = int(phase_row_start)
        if branch == 'ap':
            min_rows = phase_row_start + phase_rows
        else:
            min_rows = dfs_row_start + dfs_source_rows

        matrix_t = _load_mat_matrix(file_path, mat_var_name, min_rows=min_rows)
        if matrix_t is None:
            return None
        return process_precomputed_ratio_dfs_matrix(
            matrix_t,
            ap_third_channel=ap_third_channel,
            ap_format=ap_format,
            branch=branch,
            per_channel_normalize=per_channel_normalize,
            imagenet_normalize=imagenet_normalize,
            ap_output_size=ap_output_size,
            dfs_output_size=dfs_output_size,
            dfs_source_rows=dfs_source_rows,
            dfs_row_start=dfs_row_start,
            amp_rows=amp_rows,
            phase_rows=phase_rows,
            phase_row_start=phase_row_start,
            ap_mode=ap_mode,
            ap_single_source=ap_single_source,
            dfs_pseudo_rgb_mode=dfs_pseudo_rgb_mode,
            dfs_colormap=dfs_colormap,
            dfs_log_scale=dfs_log_scale,
        )

    except Exception as e:
        logging.error(f"Error loading precomputed_ratio_dfs file {file_path}: {e}")
        return None
