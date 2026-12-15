# Wall Layout Agents

This directory runs the two agent methods from Table 1. **Agent from scratch** (`infer`) starts with an empty layout. **WLA** (`refine`) starts with synthetic-trained CNN predictions, adds missing walls, and refines the layout in a second pass.

## Installation

Run all commands from `agent/`. Use Linux with Python 3.12, Bash, and OpenGL/EGL support for headless rendering. On Debian or Ubuntu, install the graphics libraries with `sudo apt-get install libgl1 libegl1 libegl-mesa0 libgomp1`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install huggingface_hub
```

For the default backend, install [Claude Code](https://code.claude.com/docs/en/overview) and sign in with an account that can use the selected model. Check `claude --version` and test model access with `claude -p --model claude-opus-5 'Reply with OK.'` before starting a batch. The OpenAI backend and offline scoring only require the Python environment.

## Data preparation

Download the benchmark files into `data/` from Hugging Face [repo](https://huggingface.co/datasets/Alex1099000/WLA_benchmark). The Hugging Face CLI preserves the dataset directories.

```bash
hf download Alex1099000/WLA_benchmark --repo-type dataset --local-dir data
```

```text
data/
├── scenes.txt
├── aligned_point_clouds/
│   └── {scannet,s3dis,arkit}/<scene_id>_aligned.ply
├── manual_layout_gt/<dataset>_manual_layout.json
├── synth_priors/<dataset>.json
└── predictions/
    └── {wla,wla_cnn,tun3d,agent_from_scratch,scenescript,spatiallm}/<dataset>.json
```

The dataset contains the 275 benchmark scans, revised wall annotations, raw CNN priors with confidence scores, and saved predictions for all six methods. Wall quads are in the aligned PLY coordinate frame, in metres. Each quad uses the order `[A_bottom, B_bottom, A_top, B_top]`. Keep the wall order when evaluating predictions.

## Run

```bash
DATASET=scannet
python run_agent.py infer "$DATASET" \
  --ply-dir "data/aligned_point_clouds/$DATASET" --workers 2

python run_agent.py refine "$DATASET" \
  --ply-dir "data/aligned_point_clouds/$DATASET" \
  --prior "data/synth_priors/$DATASET.json" --workers 2
```

| Dataset argument | Scenes | WLA prior confidence | WLA refine mode |
| --- | ---: | ---: | --- |
| `scannet` | 157 | 0.38 | Geometry-first |
| `s3dis` | 68 | 0.42 | Evidence-based with height refinement |
| `arkit` | 50 | 0.43 | Geometry-first |

Claude Code defaults to `claude-opus-5` with `high` reasoning effort. Use `--model`, `--effort`, or `--claude-bin` to override the defaults. Use `--scenes subset.txt` to run a subset, with one scene ID per line. With Claude Code, Infer batches are written to `runs_claude_batches/` and WLA batches to `refine_agent/batches/`. Each batch's `state.json` records the output paths.

### OpenAI API

You can also run an agent via the API. You Set `OPENAI_API_KEY` in the environment or in the ignored `agent/.env` file, then select the OpenAI backend. It defaults to `gpt-6.1-sol` with `high` reasoning effort for the layout agent. You can select another model with image input and function calling through the Responses API using `--model`.

```bash
DATASET=scannet
python run_agent.py infer "$DATASET" --backend openai \
  --ply-dir "data/aligned_point_clouds/$DATASET" --workers 2

python run_agent.py refine "$DATASET" --backend openai \
  --ply-dir "data/aligned_point_clouds/$DATASET" \
  --prior "data/synth_priors/$DATASET.json" --workers 2
```

## Eval

Score the six saved methods on all three datasets:

```bash
python evaluate.py --data-root data --out eval_results/table1.json
```

Add `--dataset scannet` or `--method wla` to filter the results. The evaluator matches all four wall corners in 3D within 0.4 m, pools counts by dataset, and computes micro F1 directly from the saved predictions and annotations. The saved predictions use the final axis alignment and corner welding for both agents (7° tolerance, 0.10 m radius for WLA and 0.15 m for Agent from scratch). This gives WLA 68.9 on S3DIS, up from 68.7 in Table 1 before the final pass. The other 17 table cells match to one decimal place.

Score an agent batch after it finishes. Substitute its directory for `BATCH_DIR`:

```bash
python evaluate.py --data-root data --dataset scannet --method refine \
  --batch BATCH_DIR --out eval_results/new.json
```

Use `--method infer` for Agent from scratch. Pass the same `--scenes` file if the run used a subset. For WLA, evaluation applies the final alignment and welding to a copy of the second-phase output. New model runs can produce different walls.
