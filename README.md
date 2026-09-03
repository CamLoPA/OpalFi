# MotionQ

MotionQ is a geometry-conditioned motion-measure model for WiFi CSI gesture recognition. This repository contains a compact, reproducible implementation and a MATLAB pipeline in Widar for converting raw Intel 5300 CSI into the synchronized amplitude/phase (AP) and Doppler-spectrum (DFS) inputs used by the model.

The default release uses four operator hypotheses (`H=4`). Its only signal path is:

```text
per-link AP and DFS
  -> 512-D link feature
  -> active-layout canonical frame
  -> four anchored, learnable operator hypotheses
  -> analytic bistatic projection q
  -> coordinate-mandatory harmonic conditioning
  -> two-support motion measure
  -> support-exchange-invariant moment chart
  -> per-hypothesis class probability
  -> uniform probability marginalization
```

The training objective is

```text
NLL(full observation)
  + 0.35 * smooth_worst(single-retained-link NLLs)
```

Every auxiliary view retains exactly one link. Within each view, every hypothesis predicts independently and the class probabilities are uniformly marginalized in the same way as in the full observation.

## Design guarantees

- Receiver coordinates are looked up from the active link IDs at every
  forward pass.
- Tx/Rx geometry defines a translation- and rotation-equivariant canonical
  frame.
- The four initial Widar anchors are the cell centers of the 180-degree
  sector `[-45, 135]`: `[-22.5, 22.5, 67.5, 112.5]` degrees.
- The analytic bistatic operator is the only input to the harmonic
  conditioning coefficients.
- The harmonic basis has no constant component and Stage 2 has no
  coordinate-free residual path.
- Hypotheses are combined at the probability level, never by averaging
  logits.
- The implementation performs no target adaptation, target validation,
  target-based model selection, or checkpoint selection.

## Repository layout

```text
MotionQ/model.py          selected operator generator, hard Stage 2, and LOO
MotionQ/cli.py            public training entry point
training.py               frozen optimization/evaluation loop
src/                      frozen encoder, motion decoder, and physics core
configs/widar_w2_o1.yaml  H=4 Widar W2-o1 reference protocol
matlab/                   Widar CSI preprocessing
tests/                    source-identity and structural regression tests
```

## Verification

```bash
python -m compileall MotionQ src training.py scripts tests
pytest -q
```

Before a full training run, validate the resolved sample counts:

```bash
python scripts/check_dataset.py --config configs/widar_w2_o1.yaml
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

For development and regression tests:

```bash
pip install -e ".[test]"
```

On Windows, activate the environment with
`.venv\\Scripts\\activate` instead.

MATLAB preprocessing requires the Signal Processing Toolbox and Image
Processing Toolbox. Reading Intel 5300 `.dat` files additionally requires
`read_bf_file.m` and `get_scaled_csi.m` from the Intel 5300 CSI Tool. Those
third-party functions and the Widar data are not redistributed here.

## Prepare Widar data

Raw captures are expected to use names such as
`user1-2-3-4-5-r2.dat`. The receiver suffix is converted to the synchronized
file name `1-2-3-4-5-2.mat`.

```matlab
addpath('matlab');
preprocess_widar_dataset('/path/to/raw_widar', '/path/to/precomputed_widar');
validate_widar_output('/path/to/precomputed_widar');
```

Each generated file contains one single-precision `csiadata` matrix with
shape `181 x 224`:

| Rows | Quantity | Shape |
| --- | --- | --- |
| 1--30 | CSI-ratio amplitude | `30 x 224` |
| 31--60 | wrapped CSI-ratio phase in `[0,1]` | `30 x 224` |
| 61--181 | normalized Doppler spectrum at -60--60 Hz | `121 x 224` |

For an already loaded complex CSI tensor, call:

```matlab
csiadata = build_widar_ratio_dfs(csi_packets, 1000, 224);
```

`csi_packets` must have shape `packets x 30 subcarriers x 3 antennas`.
The Python loader then presents a synchronized event as AP
`[N, 60, 224]`, DFS `[N, 121, 224]`, and `N` receiver IDs.

## Reproduce the Widar W2-o1 protocol

Set `data.root` in `configs/widar_w2_o1.yaml` to the directory containing
the precomputed `.mat` files, then validate the sample index:

```bash
python scripts/check_dataset.py --config configs/widar_w2_o1.yaml
```

Train and evaluate:

```bash
python scripts/train.py --config configs/widar_w2_o1.yaml
```

The provided configuration uses:

- RAMAT2 users 1--9, orientations 2/3/4/5, and layouts `[1,2]` and `[2,3]`
  for source training;
- RAMAT2B users 10--17, orientation 1, and layout `[2,5]` for reporting;
- `10,800` training samples, no source validation split, and `1,200` target
  reporting samples;
- `H=4`, `K=2`, four motion hypotheses, and two support atoms;
- 13,520 optimizer steps with learning-rate drops at 3,380 and 8,450;
- fixed reports at steps 12,168, 12,506, 12,844, 13,182, and 13,520.

Target labels are used only to report those fixed evaluations. They do not
select a checkpoint or tune a hyperparameter. The trainer writes
`history.json` and `summary.json`; it deliberately does not save model
checkpoints.

Other Widar tasks can be defined by copying the YAML file and changing only
the split, active receiver layouts, schedule, and output directory. The
model source does not need task-specific edits.

## Configuration notes

The receiver table and transmitter position are explicit in the YAML file.
`pair_ids` are one-based receiver identifiers and are resolved against this
table during the forward pass. A layout is rejected if its active receiver
centroid coincides with the transmitter because that geometry cannot define
the canonical reference axis.

Set `model.pretrained_backbone: false` for fully offline initialization.
When it is `true`, torchvision may download pretrained ResNet-18 weights on
the first run.
