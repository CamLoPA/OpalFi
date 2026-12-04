from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat


def _normalize(x):
    lo, hi = x.amin(), x.amax()
    if hi > lo:
        return (x-lo) / (hi-lo)
    return torch.zeros_like(x)


def prepare_link(csiadata):
    x = torch.as_tensor(csiadata, dtype=torch.float32)
    if x.shape != (181, 224):
        raise ValueError(f'Expected csiadata with shape (181, 224), got {tuple(x.shape)}.')
    x = torch.nan_to_num(x, nan=0., posinf=1., neginf=0.)
    ap = torch.cat((_normalize(x[:30]), _normalize(x[30:60])), dim=0)
    return ap, _normalize(x[60:])


def load_link(path):
    path = Path(path)
    try:
        x = loadmat(path, variable_names=('csiadata',))['csiadata']
    except NotImplementedError:
        import h5py
        with h5py.File(path, 'r') as f:
            x = f['csiadata'][()].T
    return prepare_link(np.asarray(x, dtype=np.float32))


def load_event(paths):
    links = tuple(load_link(path) for path in paths)
    if not 1 <= len(links) <= 6:
        raise ValueError('An event must include one to six synchronized receiver files.')
    ap, dfs = zip(*links)
    return torch.stack(ap), torch.stack(dfs)
