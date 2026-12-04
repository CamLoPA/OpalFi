# OpalFi

OpalFi is a geometry-conditioned model for Wi-Fi activity recognition. It combines amplitude–phase (AP) and Doppler frequency spectrum (DFS) features from synchronized receiver links, then averages the class probabilities from four geometric hypotheses.

This repository contains the model and data preprocessing code. It does not contain datasets, trained weights, or the experiment training and evaluation scripts.

## Files

| File | Purpose |
| --- | --- |
| `opalfi.py` | PyTorch model and its prediction and support outputs |
| `preprocess.py` | Loads and normalizes one or more processed receiver recordings |
| `preprocess_widar.m` | Converts a raw Widar Intel 5300 recording |
| `preprocess_wicv.m` | Converts a raw WiCV MATLAB recording |
| `build_ratio_dfs.m` | Shared CSI-ratio and Doppler preprocessing |

## Prepare the data

If you already have processed `.mat` files, skip MATLAB. Each file must represent one receiver link and contain a `csiadata` array of shape `181 × 224`: 30 amplitude rows, 30 phase rows, and 121 Doppler bins. Group only synchronized receiver recordings from the same event.

For raw data, add this repository to the MATLAB path and install the Signal Processing Toolbox and Image Processing Toolbox. Widar conversion also requires the Intel 5300 CSI Tool MATLAB functions `read_bf_file` and `get_scaled_csi` on the path. The WiCV input must contain `data.csi` (`packets × 30 × 3`) and one strictly increasing `data.timestamp` per packet.

```matlab
preprocess_widar('widar_rx1.dat', 'widar_rx1.mat');
preprocess_wicv('wicv_rx1_raw.mat', 'wicv_rx1.mat');
```

Run the relevant conversion once per receiver. The converters create a new `.mat` file and do not overwrite an existing one.

## Run inference

Install compatible versions of PyTorch and torchvision, plus NumPy and SciPy. Install `h5py` if you will load MATLAB v7.3 files.

```python
import numpy as np
import torch

from opalfi import OpalFi
from preprocess import load_event

ap, dfs = load_event(["widar_rx1.mat", "widar_rx5.mat"])
receivers = np.loadtxt("receiver_xy.csv", delimiter=",")

model = OpalFi(num_classes=6).eval()
state_dict = torch.load("opalfi_weights.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)

with torch.inference_mode():
    log_probs = model(ap.unsqueeze(0), dfs.unsqueeze(0), receivers)
    class_index = log_probs.argmax(dim=-1).item()
```

Provide a compatible trained state dictionary and its class order. `receiver_xy.csv` is a user-supplied file with one `(x, y)` row per receiver, in metres relative to the transmitter and in the same order as the input files. Use the carrier frequency and position scale from the training configuration if they differ from the constructor defaults.

The model accepts one to six links per event. For batched inputs, AP and DFS have shapes `[batch, links, 60, 224]` and `[batch, links, 121, 224]`. An optional Boolean `link_mask` of shape `[batch, links]` marks active links; each event must have at least one. `forward` returns fused class log-probabilities. `forward_with_supports` also returns per-hypothesis logits and latent supports, which are not ground-truth body trajectories.

## Release verification

The released Python preprocessing and model code were checked on two Widar tasks using the original test sets and trained weights. We evaluated epochs 36–40 for each of three seeds, averaged those epochs within each seed, and report the mean and standard deviation across seeds.

| Test protocol | Archived accuracy | Release accuracy |
| --- | ---: | ---: |
| W5: train on `o3`, test on `o1` | 71.55 ± 1.97% | 71.55 ± 1.97% |
| W6: train on `o2` and `o5`, test on `o1` | 85.08 ± 0.88% | 85.08 ± 0.88% |

All fused class predictions matched the archived predictions. This check used preprocessed receiver recordings; it did not repeat training or rerun raw MATLAB preprocessing.
