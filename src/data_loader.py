import os
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
import numpy as np
import glob
import logging

from .utils import parse_filename
from .preprocess import AP_THIRD_CHANNEL_MODES, DFS_PSEUDO_RGB_MODES, DFS_COLORMAP_NAMES
from .precomputed_dfs import (
    load_precomputed_ratio_dfs_pair,
    load_amp_phase_pair,
    resolve_precomputed_branch,
    precomputed_sizes_from_config,
    precomputed_dfs_rows_from_config,
    precomputed_dual_spatial,
    PRECOMPUTED_AP_MODES,
    PRECOMPUTED_AP_SINGLE_SOURCES,
    PRECOMPUTED_AMP_ROWS,
    PRECOMPUTED_PHASE_ROWS,
    PRECOMPUTED_DFS_ROW_START,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def resolve_split_antenna_pairs(config: dict, split: str) -> list:
    """Resolve antenna pairs for train or test (cross-layout / cross-orientation splits)."""
    if split not in ('train', 'test'):
        raise ValueError(f"split must be 'train' or 'test', got '{split}'.")

    legacy = config.get('selected_antenna_pairs')
    train_pairs = config.get('train_antenna_pairs')
    test_pairs = config.get('test_antenna_pairs')

    if split == 'test':
        if test_pairs is not None:
            pairs = list(test_pairs)
        elif legacy is not None:
            pairs = list(legacy)
        else:
            raise ValueError('Set test_antenna_pairs or selected_antenna_pairs.')
    else:
        if train_pairs is not None:
            pairs = list(train_pairs)
        elif legacy is not None:
            pairs = list(legacy)
        else:
            raise ValueError(
                'Set train_antenna_pairs, train_antenna_layouts, or selected_antenna_pairs.'
            )

    if not pairs:
        raise ValueError(f'{split} antenna pairs is empty.')
    return pairs


def resolve_train_antenna_layouts(config: dict) -> list[list]:
    """Return list of transceiver-pair layouts used during training."""
    layouts = config.get('train_antenna_layouts')
    if layouts is not None:
        if not layouts:
            raise ValueError('train_antenna_layouts is empty.')
        return [list(layout) for layout in layouts]
    return [resolve_split_antenna_pairs(config, 'train')]


def setup_antenna_pairs_config(config: dict) -> tuple[list[list], list]:
    """Populate config with train layouts / test pairs and validate dimensions."""
    train_layouts = resolve_train_antenna_layouts(config)
    test_pairs = resolve_split_antenna_pairs(config, 'test')

    layout_sizes = {len(layout) for layout in train_layouts}
    if len(layout_sizes) != 1:
        raise ValueError(
            f'All train_antenna_layouts must have the same pair count, got: {train_layouts}'
        )
    num_pairs = layout_sizes.pop()
    if len(test_pairs) != num_pairs:
        raise ValueError(
            f'Each train layout uses {num_pairs} pairs but test_antenna_pairs {test_pairs} '
            f'has {len(test_pairs)}.'
        )

    config['train_antenna_layouts'] = train_layouts
    config['train_antenna_pairs'] = train_layouts[0]
    config['test_antenna_pairs'] = test_pairs
    config['num_antenna_pairs'] = num_pairs
    return train_layouts, test_pairs


def union_antenna_pairs(layouts: list[list]) -> list:
    """Sorted unique transceiver pair ids referenced by training layouts."""
    return sorted({pair for layout in layouts for pair in layout})


def filter_files(data_path, split_config, selected_antenna_pairs, gesture_list=None):
    all_files = glob.glob(os.path.join(data_path, '*.mat'))
    filtered_files = []
    found_gestures = set()

    for file_path in all_files:
        filename = os.path.splitext(os.path.basename(file_path))[0]
        indices = parse_filename(filename)
        if not indices:
            logging.warning(f'Could not parse filename: {filename}')
            continue

        if indices['antenna_pair'] not in selected_antenna_pairs:
            continue

        match = True
        for key, allowed_indices in split_config.items():
            if allowed_indices and indices[key] not in allowed_indices:
                match = False
                break
        if not match:
            continue

        if gesture_list and indices['gesture'] not in gesture_list:
            continue

        filtered_files.append(file_path)
        found_gestures.add(indices['gesture'])

    return filtered_files, sorted(list(found_gestures))


class WidarDataset(Dataset):
    SUPPORTED_MODES = ('raw_csi', 'precomputed_ratio_dfs')

    def __init__(
        self,
        file_paths,
        config,
        gesture_map,
        data_input_mode='raw_csi',
        selected_antenna_pairs=None,
        antenna_layouts=None,
        desynchronize_links=False,
    ):
        if data_input_mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Invalid data_input_mode '{data_input_mode}'. "
                f"Choose from {self.SUPPORTED_MODES}."
            )

        self.file_paths = file_paths
        self.config = config
        self.gesture_map = gesture_map
        self.data_input_mode = data_input_mode
        self.desynchronize_links = bool(desynchronize_links)
        self.return_domain_metadata = bool(config.get('return_domain_metadata', False))
        self.antenna_layouts = None
        if antenna_layouts is not None:
            self.antenna_layouts = [list(layout) for layout in antenna_layouts]
            if not self.antenna_layouts:
                raise ValueError('antenna_layouts is empty.')
            self.selected_antenna_pairs = self.antenna_layouts[0]
        else:
            if selected_antenna_pairs is None:
                selected_antenna_pairs = config.get('selected_antenna_pairs', [])
            self.selected_antenna_pairs = list(selected_antenna_pairs)
            if not self.selected_antenna_pairs:
                raise ValueError('selected_antenna_pairs is empty for this dataset split.')
        self.num_antennas_total = 3

        if data_input_mode == 'raw_csi':
            self.mat_var_name = config.get('raw_csi_mat_variable_name', 'package')
        else:
            self.mat_var_name = config.get('mat_variable_name', 'csiadata')

        self.per_channel_normalize = config.get('apply_per_channel_normalize', True)
        self.imagenet_normalize = config.get('apply_imagenet_normalize', True)
        self.ap_third_channel = config.get('ap_third_channel', 'abs_diff')
        self.precomputed_ap_format = config.get('precomputed_ap_format', 'legacy')
        self.precomputed_ap_mode = config.get('precomputed_ap_mode', 'pseudo_rgb')
        self.precomputed_branch = resolve_precomputed_branch(config)
        self.dfs_pseudo_rgb_mode = config.get('dfs_pseudo_rgb_mode', 'replicate')
        self.dfs_colormap = config.get('dfs_colormap', 'jet')
        self.dfs_log_scale = config.get('dfs_log_scale', False)
        self.ap_output_size = None
        self.dfs_output_size = None
        self.dfs_source_rows = None
        self.precomputed_amp_rows = PRECOMPUTED_AMP_ROWS
        self.precomputed_phase_rows = PRECOMPUTED_PHASE_ROWS
        self.precomputed_phase_row_start = PRECOMPUTED_AMP_ROWS
        self.ap_single_source = None
        self.dfs_row_start = int(
            config.get('precomputed_dfs_row_start', PRECOMPUTED_DFS_ROW_START)
        )
        self.dual_spatial = False

        if data_input_mode == 'precomputed_ratio_dfs':
            self.ap_output_size, self.dfs_output_size = precomputed_sizes_from_config(config)
            self.dfs_source_rows = precomputed_dfs_rows_from_config(config)
            self.precomputed_amp_rows = int(
                config.get('precomputed_amp_rows', PRECOMPUTED_AMP_ROWS)
            )
            self.precomputed_phase_rows = int(
                config.get('precomputed_phase_rows', PRECOMPUTED_PHASE_ROWS)
            )
            self.precomputed_phase_row_start = int(
                config.get(
                    'precomputed_phase_row_start', self.precomputed_amp_rows
                )
            )
            self.ap_single_source = config.get('precomputed_ap_single_source')
            if self.ap_single_source is not None and self.ap_single_source not in PRECOMPUTED_AP_SINGLE_SOURCES:
                raise ValueError(
                    f"Invalid precomputed_ap_single_source '{self.ap_single_source}'. "
                    f"Choose from {PRECOMPUTED_AP_SINGLE_SOURCES}."
                )
            self.dual_spatial = precomputed_dual_spatial(config)
            if self.dfs_pseudo_rgb_mode not in DFS_PSEUDO_RGB_MODES:
                raise ValueError(
                    f"Invalid dfs_pseudo_rgb_mode '{self.dfs_pseudo_rgb_mode}'. "
                    f"Choose from {DFS_PSEUDO_RGB_MODES}."
                )
            if self.dfs_colormap not in DFS_COLORMAP_NAMES:
                raise ValueError(
                    f"Invalid dfs_colormap '{self.dfs_colormap}'. "
                    f"Choose from {DFS_COLORMAP_NAMES}."
                )
            if self.precomputed_ap_mode not in PRECOMPUTED_AP_MODES:
                raise ValueError(
                    f"Invalid precomputed_ap_mode '{self.precomputed_ap_mode}'. "
                    f"Choose from {PRECOMPUTED_AP_MODES}."
                )
            if (
                self.precomputed_branch in ('ap', 'both')
                and self.precomputed_ap_mode == 'pseudo_rgb'
                and self.precomputed_ap_format not in ('legacy', 'sin_cos')
            ):
                raise ValueError(
                    f"Invalid precomputed_ap_format '{self.precomputed_ap_format}'. "
                    "Choose 'legacy' or 'sin_cos'."
                )
            if (
                self.precomputed_branch in ('ap', 'both')
                and self.precomputed_ap_mode == 'pseudo_rgb'
                and self.precomputed_ap_format == 'legacy'
                and self.ap_third_channel not in AP_THIRD_CHANNEL_MODES
            ):
                raise ValueError(
                    f"Invalid ap_third_channel '{self.ap_third_channel}'. "
                    f"Choose from {AP_THIRD_CHANNEL_MODES}."
                )
            logging.info(
                f'precomputed_ratio_dfs: branch={self.precomputed_branch}, '
                f'ap_mode={self.precomputed_ap_mode}, ap_format={self.precomputed_ap_format}, '
                f'ap_size={self.ap_output_size}, dfs_size={self.dfs_output_size}, '
                f'amp_rows={self.precomputed_amp_rows}, phase_rows={self.precomputed_phase_rows}, '
                f'dfs_row_start={self.dfs_row_start}, dfs_source_rows={self.dfs_source_rows}, '
                f'ap_single_source={self.ap_single_source}, '
                f'dual_spatial={self.dual_spatial}, '
                f'dfs_pseudo_rgb_mode={self.dfs_pseudo_rgb_mode}, '
                f'dfs_colormap={self.dfs_colormap}, dfs_log_scale={self.dfs_log_scale}'
            )

        if data_input_mode == 'raw_csi':
            self.antenna_selection_indices = config.get('antenna_selection_indices', [0, 1])
            if len(self.antenna_selection_indices) != 2:
                raise ValueError(
                    'antenna_selection_indices must contain exactly two RX antenna blocks [num, den].'
                )
            logging.info(
                f'raw_csi: transceiver_pairs={self.selected_antenna_pairs}, '
                f'csi_ratio_antennas={self.antenna_selection_indices}, '
                f'frontend={config.get("raw_csi_frontend", "ap")}'
            )

        self._build_sample_index()
        self.doppler_path_targets = None
        path_cache = config.get('doppler_path_target_cache')
        if path_cache:
            if self.return_domain_metadata:
                raise ValueError(
                    'doppler_path_target_cache and return_domain_metadata '
                    'cannot be enabled together.'
                )
            artifact = torch.load(path_cache, map_location='cpu', weights_only=True)
            if not isinstance(artifact, dict) or 'targets' not in artifact:
                raise ValueError(
                    f'Invalid Doppler path target cache: {path_cache}'
                )
            self.doppler_path_targets = artifact['targets']

    def _build_sample_index(self):
        self.samples = {}
        for f_path in self.file_paths:
            indices = parse_filename(os.path.splitext(os.path.basename(f_path))[0])
            if not indices:
                continue
            sample_key = (
                indices['user'], indices['gesture'], indices['location'],
                indices['orientation'], indices['repetition'],
            )
            if sample_key not in self.samples:
                self.samples[sample_key] = {}
            self.samples[sample_key][indices['antenna_pair']] = f_path

        self.valid_sample_keys = []
        if self.antenna_layouts:
            for sample_key, antenna_files in self.samples.items():
                for layout in self.antenna_layouts:
                    if all(ap in antenna_files for ap in layout):
                        self.valid_sample_keys.append((sample_key, tuple(layout)))
        else:
            self.valid_sample_keys = [
                key for key, antenna_files in self.samples.items()
                if all(ap in antenna_files for ap in self.selected_antenna_pairs)
            ]

    def _resolve_sample(self, idx):
        entry = self.valid_sample_keys[idx]
        if self.antenna_layouts:
            sample_key, layout = entry
            return sample_key, list(layout)
        return entry, self.selected_antenna_pairs

    def _pair_ids_tensor(self, active_pairs):
        return torch.tensor(active_pairs, dtype=torch.long)

    def _file_for_pair(self, sample_key, antenna_files, pair_id, pair_slot):
        """Resolve one link file, optionally breaking event-level synchrony.

        For the desynchronized research control, the first link comes from the
        indexed event while later links come from another repetition of the
        same user/gesture/location/orientation. This preserves labels, domain,
        input dimensionality, and dataset size, but removes the shared motion
        realization across links.
        """
        if not self.desynchronize_links or pair_slot == 0:
            return antenna_files.get(pair_id)

        user, gesture, location, orientation, repetition = sample_key
        repetitions = sorted(
            key[4]
            for key in self.samples
            if key[:4] == (user, gesture, location, orientation)
            and pair_id in self.samples[key]
        )
        if len(repetitions) < 2:
            return antenna_files.get(pair_id)
        repetition_index = repetitions.index(repetition)
        partner_repetition = repetitions[(repetition_index + pair_slot) % len(repetitions)]
        partner_key = (user, gesture, location, orientation, partner_repetition)
        return self.samples[partner_key].get(pair_id)

    def __len__(self):
        return len(self.valid_sample_keys)

    def _load_raw_csi(self, file_path):
        try:
            mat_data = loadmat(file_path)
            if self.mat_var_name not in mat_data:
                logging.error(f"Variable '{self.mat_var_name}' not found in {file_path}.")
                return None

            csi_raw = torch.from_numpy(mat_data[self.mat_var_name].astype(np.complex64))
            if csi_raw.shape[0] != self.num_antennas_total * 30:
                logging.warning(f'Expected (90, T) in {file_path}, got {csi_raw.shape}. Skipping.')
                return None
            if csi_raw.shape[1] == 0:
                logging.warning(f'File {file_path} contains empty CSI data.')
                return None

            csi_3ant = csi_raw.view(self.num_antennas_total, 30, -1)
            if torch.isnan(csi_3ant.real).any() or torch.isinf(csi_3ant.real).any() or \
               torch.isnan(csi_3ant.imag).any() or torch.isinf(csi_3ant.imag).any():
                real_clean = torch.nan_to_num(csi_3ant.real, nan=0.0, posinf=0.0, neginf=0.0)
                imag_clean = torch.nan_to_num(csi_3ant.imag, nan=0.0, posinf=0.0, neginf=0.0)
                csi_3ant = torch.complex(real_clean, imag_clean)

            return csi_3ant.to(torch.complex64)
        except Exception as e:
            logging.error(f'Error loading raw CSI file {file_path}: {e}')
            return None

    def _load_and_process_pair(self, file_path):
        if self.data_input_mode == 'raw_csi':
            return self._load_raw_csi(file_path)

        if self.dfs_pseudo_rgb_mode == 'learnable' and self.precomputed_branch == 'dfs':
            return load_amp_phase_pair(file_path, mat_var_name=self.mat_var_name)

        return load_precomputed_ratio_dfs_pair(
            file_path,
            mat_var_name=self.mat_var_name,
            ap_third_channel=self.ap_third_channel,
            ap_format=self.precomputed_ap_format,
            branch=self.precomputed_branch,
            per_channel_normalize=self.per_channel_normalize,
            imagenet_normalize=self.imagenet_normalize,
            ap_mode=self.precomputed_ap_mode,
            ap_output_size=self.ap_output_size,
            dfs_output_size=self.dfs_output_size,
            dfs_source_rows=self.dfs_source_rows,
            dfs_row_start=self.dfs_row_start,
            amp_rows=self.precomputed_amp_rows,
            phase_rows=self.precomputed_phase_rows,
            phase_row_start=self.precomputed_phase_row_start,
            ap_single_source=self.ap_single_source,
            dfs_pseudo_rgb_mode=self.dfs_pseudo_rgb_mode,
            dfs_colormap=self.dfs_colormap,
            dfs_log_scale=self.dfs_log_scale,
        )

    def __getitem__(self, idx):
        sample_key, active_pairs = self._resolve_sample(idx)
        _, gesture, _, _, _ = sample_key
        antenna_files = self.samples[sample_key]
        pair_ids = self._pair_ids_tensor(active_pairs)

        if self.data_input_mode == 'raw_csi':
            pair_tensors = []
            for pair_slot, ap_index in enumerate(active_pairs):
                file_path = self._file_for_pair(
                    sample_key, antenna_files, ap_index, pair_slot
                )
                if not file_path:
                    logging.error(
                        f'Missing transceiver-pair file {ap_index} in sample {sample_key}'
                    )
                    return torch.empty(0), -1
                processed = self._load_raw_csi(file_path)
                if processed is None:
                    return torch.empty(0), -1
                pair_tensors.append(processed)

            max_t = max(t.shape[-1] for t in pair_tensors)
            if any(t.shape[-1] < max_t for t in pair_tensors):
                pair_tensors = [
                    torch.nn.functional.pad(t, (0, max_t - t.shape[-1]))
                    if t.shape[-1] < max_t else t
                    for t in pair_tensors
                ]

            label = self.gesture_map.get(gesture, -1)
            if label == -1:
                return torch.empty(0), -1
            if len(pair_tensors) == 1:
                return pair_tensors[0], pair_ids, torch.tensor(label, dtype=torch.long)
            return torch.stack(pair_tensors, dim=0), pair_ids, torch.tensor(label, dtype=torch.long)

        if self.dfs_pseudo_rgb_mode == 'learnable' and self.precomputed_branch == 'dfs':
            pair_tensors = []
            for pair_slot, ap_index in enumerate(active_pairs):
                file_path = self._file_for_pair(
                    sample_key, antenna_files, ap_index, pair_slot
                )
                if not file_path:
                    logging.error(f'Missing file for antenna pair {ap_index} in sample {sample_key}')
                    return torch.empty(0), -1
                processed = self._load_and_process_pair(file_path)
                if processed is None:
                    return torch.empty(0), -1
                pair_tensors.append(processed)

            max_t = max(t.shape[-1] for t in pair_tensors)
            if any(t.shape[-1] < max_t for t in pair_tensors):
                pair_tensors = [
                    torch.nn.functional.pad(t, (0, max_t - t.shape[-1])) if t.shape[-1] < max_t else t
                    for t in pair_tensors
                ]

            label = self.gesture_map.get(gesture, -1)
            if label == -1:
                return torch.empty(0), -1
            if len(pair_tensors) == 1:
                return pair_tensors[0], pair_ids, torch.tensor(label, dtype=torch.long)
            return torch.stack(pair_tensors, dim=0), pair_ids, torch.tensor(label, dtype=torch.long)

        if self.dual_spatial:
            ap_tensors, dfs_tensors, path_tensors = [], [], []
            for pair_slot, ap_index in enumerate(active_pairs):
                file_path = self._file_for_pair(
                    sample_key, antenna_files, ap_index, pair_slot
                )
                if not file_path:
                    logging.error(f'Missing file for antenna pair {ap_index} in sample {sample_key}')
                    return torch.empty(0), torch.empty(0), -1
                processed = self._load_and_process_pair(file_path)
                if processed is None or not isinstance(processed, tuple):
                    return torch.empty(0), torch.empty(0), -1
                ap_tensors.append(processed[0])
                dfs_tensors.append(processed[1])
                if self.doppler_path_targets is not None:
                    cache_key = os.path.basename(file_path)
                    if cache_key not in self.doppler_path_targets:
                        raise KeyError(
                            f'Missing Doppler path target for {cache_key}'
                        )
                    path_tensors.append(self.doppler_path_targets[cache_key])

            label = self.gesture_map.get(gesture, -1)
            if label == -1:
                return torch.empty(0), torch.empty(0), -1
            result = (
                torch.cat(ap_tensors, dim=0).float(),
                torch.cat(dfs_tensors, dim=0).float(),
                pair_ids,
                torch.tensor(label, dtype=torch.long),
            )
            if self.doppler_path_targets is not None:
                return result + (torch.stack(path_tensors, dim=0).float(),)
            if self.return_domain_metadata:
                _, _, location, orientation, _ = sample_key
                return result + (torch.tensor(
                    [location, orientation], dtype=torch.long
                ),)
            return result

        pair_tensors = []
        for pair_slot, ap_index in enumerate(active_pairs):
            file_path = self._file_for_pair(
                sample_key, antenna_files, ap_index, pair_slot
            )
            if not file_path:
                logging.error(f'Missing file for antenna pair {ap_index} in sample {sample_key}')
                return torch.empty(0), -1
            processed = self._load_and_process_pair(file_path)
            if processed is None:
                return torch.empty(0), -1
            pair_tensors.append(processed)

        label = self.gesture_map.get(gesture, -1)
        if label == -1:
            return torch.empty(0), -1
        return torch.cat(pair_tensors, dim=0).float(), pair_ids, torch.tensor(label, dtype=torch.long)


def raw_csi_collate_fn(batch):
    """Pad variable-length complex CSI; supports (3,30,T) or (N,3,30,T) per sample."""
    batch = [
        (data, pair_ids, label)
        for data, pair_ids, label in batch
        if data.numel() > 0 and label != -1
    ]
    if not batch:
        return torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)

    max_t = max(item[0].shape[-1] for item in batch)
    padded, labels, pair_ids_list, lengths = [], [], [], []
    for data, pair_ids, label in batch:
        if data.ndim == 3:
            data = data.unsqueeze(0)
        pair_lengths = []
        pair_tensors = []
        for pair_idx in range(data.shape[0]):
            pair = data[pair_idx]
            pair_lengths.append(pair.shape[-1])
            if pair.shape[-1] < max_t:
                pair = torch.nn.functional.pad(pair, (0, max_t - pair.shape[-1]))
            pair_tensors.append(pair)
        stacked = torch.stack(pair_tensors, dim=0)
        padded.append(stacked)
        labels.append(label)
        pair_ids_list.append(pair_ids)
        lengths.append(pair_lengths)

    out = torch.stack(padded, dim=0)
    if out.shape[1] == 1:
        out = out.squeeze(1)
        lengths = torch.tensor([row[0] for row in lengths], dtype=torch.long)
    else:
        lengths = torch.tensor(lengths, dtype=torch.long)

    return out, torch.stack(pair_ids_list, dim=0), torch.stack(labels, dim=0), lengths


def amp_phase_collate_fn(batch):
    """Pad variable-length amp/phase maps; supports (2,30,T) or (N,2,30,T) per sample."""
    batch = [
        (data, pair_ids, label)
        for data, pair_ids, label in batch
        if data.numel() > 0 and label != -1
    ]
    if not batch:
        return torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)

    max_t = max(item[0].shape[-1] for item in batch)
    padded, labels, pair_ids_list, lengths = [], [], [], []
    for data, pair_ids, label in batch:
        if data.ndim == 3:
            data = data.unsqueeze(0)
        pair_lengths = []
        pair_tensors = []
        for pair_idx in range(data.shape[0]):
            pair = data[pair_idx]
            pair_lengths.append(pair.shape[-1])
            if pair.shape[-1] < max_t:
                pair = torch.nn.functional.pad(pair, (0, max_t - pair.shape[-1]))
            pair_tensors.append(pair)
        stacked = torch.stack(pair_tensors, dim=0)
        padded.append(stacked)
        labels.append(label)
        pair_ids_list.append(pair_ids)
        lengths.append(pair_lengths)

    out = torch.stack(padded, dim=0)
    if out.shape[1] == 1:
        out = out.squeeze(1)
        lengths = torch.tensor([row[0] for row in lengths], dtype=torch.long)
    else:
        lengths = torch.tensor(lengths, dtype=torch.long)

    return out, torch.stack(pair_ids_list, dim=0), torch.stack(labels, dim=0), lengths


def precomputed_dual_collate_fn(batch):
    """Collate AP and DFS tensors with different spatial heights."""
    batch = [
        (ap, dfs, pair_ids, label)
        for ap, dfs, pair_ids, label in batch
        if ap.numel() > 0 and dfs.numel() > 0 and label != -1
    ]
    if not batch:
        return torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)
    return (
        torch.utils.data.dataloader.default_collate([item[0] for item in batch]),
        torch.utils.data.dataloader.default_collate([item[1] for item in batch]),
        torch.utils.data.dataloader.default_collate([item[2] for item in batch]),
        torch.utils.data.dataloader.default_collate([item[3] for item in batch]),
    )


def precomputed_dual_path_collate_fn(batch):
    """Collate dual-spatial inputs plus cached continuous Doppler paths."""
    batch = [
        (ap, dfs, pair_ids, label, path_target)
        for ap, dfs, pair_ids, label, path_target in batch
        if ap.numel() > 0 and dfs.numel() > 0 and label != -1
    ]
    if not batch:
        return tuple(torch.empty(0) for _ in range(5))
    return tuple(
        torch.utils.data.dataloader.default_collate(
            [item[index] for item in batch]
        )
        for index in range(5)
    )


def precomputed_dual_metadata_collate_fn(batch):
    """V6 privileged-training metadata: append (location, orientation)."""
    batch = [
        (ap, dfs, pair_ids, label, metadata)
        for ap, dfs, pair_ids, label, metadata in batch
        if ap.numel() > 0 and dfs.numel() > 0 and label != -1
    ]
    if not batch:
        return tuple(torch.empty(0) for _ in range(5))
    return tuple(
        torch.utils.data.dataloader.default_collate([item[index] for item in batch])
        for index in range(5)
    )


def custom_collate_fn(batch):
    batch = [
        (data, pair_ids, label)
        for data, pair_ids, label in batch
        if data.numel() > 0 and label != -1
    ]
    if not batch:
        return torch.empty(0), torch.empty(0), torch.empty(0)
    data, pair_ids, labels = zip(*batch)
    return (
        torch.utils.data.dataloader.default_collate(list(data)),
        torch.utils.data.dataloader.default_collate(list(pair_ids)),
        torch.utils.data.dataloader.default_collate(list(labels)),
    )


def create_dataloaders(config_path):
    config = load_config(config_path)

    data_input_mode = config.get('data_input_mode', 'raw_csi')
    if data_input_mode not in WidarDataset.SUPPORTED_MODES:
        raise ValueError(
            f"Invalid data_input_mode '{data_input_mode}'. "
            f"Choose from {WidarDataset.SUPPORTED_MODES}."
        )

    batch_size = config.get('batch_size', 32)
    gesture_list = config.get('gesture_list')
    train_config = config['train_split']
    test_config = config['test_split']
    train_layouts, test_antenna_pairs = setup_antenna_pairs_config(config)
    train_filter_pairs = union_antenna_pairs(train_layouts)
    logging.info(f'Train antenna layouts ({len(train_layouts)}): {train_layouts}')
    logging.info(f'Train file filter pairs (union): {train_filter_pairs}')
    logging.info(f'Test antenna pairs: {test_antenna_pairs}')

    if data_input_mode == 'raw_csi':
        data_path = config['data_path']
    else:
        data_path = config.get('precomputed_ratio_dfs_path')
        if not data_path:
            raise ValueError("For precomputed_ratio_dfs, set 'precomputed_ratio_dfs_path' in config.")

    logging.info(f'Data input mode: {data_input_mode}. Loading data from: {data_path}')
    if not os.path.isdir(data_path):
        raise FileNotFoundError(f'Data directory not found: {data_path}')

    train_files, train_gestures = filter_files(
        data_path, train_config, train_filter_pairs, gesture_list
    )
    test_files, test_gestures = filter_files(
        data_path, test_config, test_antenna_pairs, gesture_list
    )
    logging.info(f'Found {len(train_files)} training files.')
    logging.info(f'Found {len(test_files)} testing files.')

    if not gesture_list:
        final_gesture_list = sorted(set(train_gestures) | set(test_gestures))
        if not final_gesture_list:
            raise ValueError('No gestures found in filtered train/test files.')
        logging.info(f'Using all found gestures: {final_gesture_list}')
    else:
        final_gesture_list = sorted(gesture_list)
        found_in_data = set(train_gestures) | set(test_gestures)
        final_gesture_list = [g for g in final_gesture_list if g in found_in_data]
        if not final_gesture_list:
            raise ValueError('None of the specified gestures were found in the data splits.')
        logging.info(f'Using specified gesture_list: {final_gesture_list}')

    gesture_map = {gesture_idx: label for label, gesture_idx in enumerate(final_gesture_list)}
    config['num_classes'] = len(final_gesture_list)
    logging.info(f'Gesture map: {gesture_map}')
    logging.info(f'Number of classes: {config["num_classes"]}')

    train_dataset = WidarDataset(
        train_files, config, gesture_map, data_input_mode,
        antenna_layouts=train_layouts,
    )
    test_dataset = WidarDataset(
        test_files, config, gesture_map, data_input_mode,
        selected_antenna_pairs=test_antenna_pairs,
    )
    logging.info(f'Valid training samples: {len(train_dataset)}')
    logging.info(f'Valid testing samples: {len(test_dataset)}')

    num_workers = config.get('num_workers', 4)
    precomputed_branch = resolve_precomputed_branch(config) if data_input_mode == 'precomputed_ratio_dfs' else None
    use_dual_spatial = precomputed_dual_spatial(config) if data_input_mode == 'precomputed_ratio_dfs' else False
    config['precomputed_dual_spatial'] = use_dual_spatial
    use_learnable_dfs = (
        data_input_mode == 'precomputed_ratio_dfs'
        and precomputed_branch == 'dfs'
        and config.get('dfs_pseudo_rgb_mode') == 'learnable'
    )
    if data_input_mode == 'raw_csi':
        collate_fn = raw_csi_collate_fn
    elif use_learnable_dfs:
        collate_fn = amp_phase_collate_fn
    elif use_dual_spatial:
        collate_fn = precomputed_dual_collate_fn
    else:
        collate_fn = custom_collate_fn
    loader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': True,
        'collate_fn': collate_fn,
    }
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = True
        loader_kwargs['prefetch_factor'] = config.get('prefetch_factor', 2)

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    logging.info(f'DataLoader: num_workers={num_workers}, pin_memory=True')
    return train_loader, test_loader, config
