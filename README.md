# WLA: Bridging the Synthetic-to-Real Gap with Wall Layout Agents

Alexey Zakharov, Nikita Drozdov, Anton Konushin, Maksim Kolodiazhnyi<br>
Lomonosov Moscow State University

[Paper (PDF)](docs/WLA.pdf) · [Benchmark on Hugging Face](https://huggingface.co/datasets/Alex1099000/WLA_benchmark) · [Pretrained CNN weights](https://huggingface.co/Alex1099000/WLA_CNN)

![WLA demo showing the CNN prediction and the agent adding and refining walls in a real scan.](docs/figures/wla-demo.gif)

WLA reconstructs the walls of a room from an indoor 3D scan. A 2D CNN trained on synthetic scenes predicts wall segments and heights from top-down grids of point-height quantiles. A layout agent then inspects the scan to add missing walls. In a second pass, it refines their geometry using the measurements and views recorded for each wall.

[![WLA pipeline from an input point cloud to initial CNN walls, wall additions and the refined 3D layout.](docs/figures/method-overview.png)](docs/figures/method-overview.png)

*Figure 1. The CNN predicts the initial walls in blue (A). The agent adds missing walls in pink (B), then refines wall positions and endpoints (C).*

<details>
<summary>Figure 2. CNN predictor architecture</summary>

[![Two top-down height grids feed a shared U-Net. Its prediction heads recover each wall’s endpoints and height.](docs/figures/cnn-architecture.png)](docs/figures/cnn-architecture.png)

</details>

## Benchmark results

3D wall F1 on 275 real scans. A predicted wall matches a reference wall when all four corners can be paired within 0.4 m. Scores are computed from counts pooled over each dataset.

| Method | ScanNet | S3DIS Area 5 | ARKitScenes |
| --- | ---: | ---: | ---: |
| **WLA (CNN + agent)** | **78.2** | **68.9** | **68.3** |
| WLA (CNN only) | 65.7 | 65.9 | 50.3 |
| Agent from scratch | 74.6 | 58.4 | 66.9 |
| TUN3D | 76.0 | 61.1 | 48.3 |
| SceneScript | 41.8 | 54.5 | 34.7 |
| SpatialLM | 34.9 | 54.7 | 18.8 |

### Prediction comparison

[![Six scans from ScanNet, S3DIS and ARKitScenes. Each row compares reference walls with SceneScript, SpatialLM and WLA predictions from the same viewpoint.](docs/figures/prediction-comparison.png)](docs/figures/prediction-comparison.png)

*Figure 3. Two scenes per dataset. Reference walls are black, SceneScript and SpatialLM predictions are blue, and WLA predictions are pink. Each row uses the same camera and scale.*

### Reproduce the table

Run the following commands from the repository root. Scoring the saved predictions requires only the scene list, annotations and prediction files.

```bash
python3.12 -m venv agent/.venv
source agent/.venv/bin/activate
python -m pip install numpy huggingface_hub

hf download Alex1099000/WLA_benchmark --repo-type dataset --local-dir agent/data \
  --include 'scenes.txt' 'manual_layout_gt/*.json' 'predictions/*/*.json'
python agent/evaluate.py --data-root agent/data --out agent/eval_results/table1.json
```

## Run WLA on one scan

The benchmark includes the CNN predictions used to initialize the agent. This example starts from those predictions for ScanNet scene `scene0019_00`. Use the Python environment above on Linux with OpenGL/EGL and an authenticated Claude Code installation. The agent runs with `claude-opus-5` by default. [Agent setup and model options](agent/README.md)

```bash
python -m pip install -r agent/requirements.txt
hf download Alex1099000/WLA_benchmark --repo-type dataset --local-dir agent/data \
  --include 'aligned_point_clouds/scannet/scene0019_00_aligned.ply' 'synth_priors/scannet.json'
echo scene0019_00 > agent/data/one-scene.txt

python agent/run_agent.py refine scannet \
  --scenes agent/data/one-scene.txt \
  --ply-dir agent/data/aligned_point_clouds/scannet \
  --prior agent/data/synth_priors/scannet.json
```

Each batch writes `state.json` under `agent/refine_agent/batches/`. The scene's `run_root` points to its run directory, where `artifacts/final_walls.json` contains the reconstructed walls. To run the agent from an empty layout, use `infer` and omit `--prior`.

## Use the pretrained CNN

Install the [predictor dependencies](cnn_predictor/README.md#install-requirements) and set `dataset.ase.points_dir` and `dataset.ase.val_pkl` in the [config](cnn_predictor/configs/config_train_synth.yaml). The released checkpoint uses a single-channel angle head. From the repository root, run it on one ASE validation scan:

```bash
hf download Alex1099000/WLA_CNN wla_cnn.pth --local-dir checkpoints
sed 's/angle_representation: double_angle/angle_representation: sigmoid/' cnn_predictor/configs/config_train_synth.yaml > checkpoints/inference.yaml
python cnn_predictor/scripts/inference.py --config checkpoints/inference.yaml \
  --checkpoint checkpoints/wla_cnn.pth --dataset ase --num-samples 1 --skip-metrics --output-dir outputs/cnn
```

The wall predictions and confidence scores are saved to `outputs/cnn/predictions_with_confidences.json`.

## Train the CNN

The predictor trains on ASE, Structured3D and SpatialLM. Install the CNN dependencies and prepare the point clouds and split files using the [predictor guide](cnn_predictor/README.md). Set the dataset paths and `output_dir` in the [training config](cnn_predictor/configs/config_train_synth.yaml). Start training from the repository root.

```bash
cd cnn_predictor
python scripts/train.py --config configs/config_train_synth.yaml
```

The training run saves its best validation checkpoint as `best.pth`. The [inference script](cnn_predictor/scripts/inference.py) exports wall quads and confidence scores in `predictions_with_confidences.json`, the format accepted by the agent's `--prior` argument.
