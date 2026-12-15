# WLA CNN Predictor

A fully convolutional wall-line predictor: it turns a raw point cloud into 3D
wall quads, evaluated with the TUN3D layout matcher.

## Data

The predictor trains on ASE, Structured3D and SpatialLM. The datasets are not
redistributed with this release — point the `dataset.<name>` blocks of the
config at your copies or link them under `data/<dataset>/`. In the supplied
config, dataset paths and `output_dir` are relative to `cnn_predictor/`, even
when the YAML is copied elsewhere. CLI paths are relative to the working
directory. Every dataset follows the same contract:

```
<points_dir>/
    <scene>.bin                  # float32 rows: x, y, z, r, g, b (only XYZ feeds the model)
<train_pkl>, <val_pkl>           # one 3D PKL per split, with a data_list of scene records
    lidar_points.lidar_path      # scene file name
    axis_align_matrix            # (4, 4) point-cloud alignment
    layout_verts                 # (N, 4, 3) vertical wall quads; the loader derives the 2D segments
    horizontal_quads             # (M, 4, 3) floor/ceiling quads for evaluation; may be empty
    n_quads_eval                 # number of quads counted by the evaluator
```

## Install requirements

```bash
pip install torch numpy pyyaml matplotlib mmengine terminaltables scipy shapely
```

## Training

1. From `cnn_predictor/`, set the dataset paths and `output_dir` in [the training config](configs/config_train_synth.yaml).
2. Run training:

```
python scripts/train.py \
  --config configs/config_train_synth.yaml
```

Checkpoints and logs are written to the `output_dir` configured in the YAML.

## Inference

From `cnn_predictor/`, replace `<run>` with your training run directory:

```
python scripts/inference.py \
  --config configs/config_train_synth.yaml \
  --checkpoint "outputs/<run>/best.pth" \
  --split val
```

Add `--visualize` for BEV renders and `--export-obj` for wall meshes.
Metrics are printed per distance threshold.
