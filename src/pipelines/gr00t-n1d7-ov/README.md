# gr00t-n1.7
Isaac-GR00T is an open embodied AI foundation-model stack for robot manipulation and generalist control. It is designed for workflows involving perception, reasoning, and action generation in robotics applications.

<p align="center">
  <img src="README.assets/gr00t-n1d7-model-architecture.png" alt="GR00T n1.7 Model Architecture"><br>
  <em>Figure source: <a href="https://github.com/NVIDIA/Isaac-GR00T">Isaac-GR00T</a></em>
</p>

This project demonstrates an implementation the gr00t n1.7 using the OpenVINO toolkit, specifically accelerating inference on Intel platforms. It provides a comprehensive end-to-end pipeline.

## Installation

This project extends the open-source project [isaac-gr00t](https://github.com/NVIDIA/Isaac-GR00T) to provide OpenVINO acceleration features on Intel compute platforms. To set up the environment, you need to initialize and patch the submodule:

```bash
git submodule update --init --recursive isaac-gr00t
cd isaac-gr00t
```
Apply the patches:
```bash
git am --whitespace=fix ../patches/*.patch
```

### Setup Python Environment
Install the packages as prerequisites:
```bash
sudo apt install -y libegl1-mesa-dev libglu1-mesa ffmpeg

```

If you would like to use `uv`, you can set up the environment and install dependencies by running:
```bash
uv sync --all-extras
```

> Follow the [guide](https://docs.astral.sh/uv/getting-started/installation/) to install uv.
> You can run a Python file by using:
> `uv run --all-extras <your_python_file>`.

Alternatively, you can create a Python environment:
```bash
python3 -m venv gr00t_env
source gr00t_env/bin/activate
pip install -e . --extra-index https://download.pytorch.org/whl/cpu
```

## Model Preparation

Running model inference with the OpenVINO toolkit requires converting the model to the OpenVINO IR format.
You can download the finetuned checkpoint form HF on a simulation task for convenience.
```bash
uv run hf download nvidia/GR00T-N1.7-LIBERO \
  --include "libero_10/config.json" "libero_10/embodiment_id.json" \
            "libero_10/model-*.safetensors" "libero_10/model.safetensors.index.json" \
            "libero_10/processor_config.json" "libero_10/statistics.json" \
  --local-dir checkpoints/GR00T-N1.7-LIBERO
```
Alternatively, you can convert your own checkpoints trained using the Gr00t framework.

### Convert Gr00t n1.7 model
To convert the standard Gr00t n1.7 model to OpenVINO single-IR, use the `export_ov_n1d7_single_ov.py` script.

**Arguments:**
- `--model-path`: local checkpoint directory to export from
- `--dataset-path`: optional; use a real sample source to capture representative input shapes, or omit it to use dummy capture mode
- `--embodiment-tag`: embodiment configuration to load from the checkpoint and sample
- `--output-dir`: directory where the merged IR, metadata, and copied checkpoint config files are written
- `--precision fp16`: save the exported OpenVINO weights with fp16 compression
- `--device`: optional; defaults to `cpu`; this script also falls back to CPU for OV verification if the requested OV device is unavailable
- `--llm-lang-tokens`: optional; reserve 64 language-token slots here for static-sequence export, or omit it to bake in the captured sequence length

> **Notice**: Using the Gr00t n1.7 model will automatically download the [nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) from Hugging Face. Due to author restrictions, downloading the model requires logging into your Hugging Face account.
> If you encounter download errors, follow the [instructions](https://huggingface.co/docs/huggingface_hub/quick-start#authentication) on how to log in and authorize your account.

Examples (`uv`):
```bash
uv run python scripts/deployment/export_ov_n1d7_single_ov.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10/ \
  --dataset-path demo_data/libero_demo/ \
  --embodiment-tag LIBERO_PANDA \
  --output-dir ~/openvino_models/libero_single_direct_ov_optimal \
  --precision fp16 \
  --llm-lang-tokens 64
```

To convert the standard Gr00t n1.7 model to Osplit-component OpenVINO, use the `export_ov_n1d7.py` script.

**Arguments:**
- `--model-path`: local checkpoint directory to export from
- `--dataset-path`: optional; use a real sample source to capture representative input shapes, or omit it to use dummy capture mode
- `--embodiment-tag`: embodiment configuration to load from the checkpoint and sample
- `--output-dir`: directory where the exported component IR files, metadata, and copied checkpoint config files are written
- `--export-mode full_pipeline`: export ViT + LLM + VL self-attention + action head
- `--use-fused-dit`: optional; export the fused denoising loop instead of a separate DiT IR when supported
- `--precision fp16`: save the exported OpenVINO weights with fp16 compression
- `--device`: optional; defaults to `cpu`, or set it to `cuda` when you want export-time PyTorch execution on GPU
- `--llm-lang-tokens`: optional; reserve 64 language-token slots here for static-sequence export, or omit it to bake in the captured sequence length

Examples (`uv`):
```bash
uv run python scripts/deployment/export_ov_n1d7.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10/ \
  --dataset-path demo_data/libero_demo/ \
  --embodiment-tag LIBERO_PANDA \
  --output-dir ~/openvino_models/libero_full_direct_optimal \
  --export-mode full_pipeline \
  --use-fused-dit \
  --precision fp16 \
  --llm-lang-tokens 64
```

### Quantize OpenVINO IR Models (INT8 / INT4)
Use `scripts/deployment/quantize_ov_n1d7.py` to apply NNCF weight compression (INT8 and/or INT4) to exported FP16 OpenVINO IR models. It supports both **Single-OV** and **Separate-OV** (split-component) directory layouts.

**Arguments:**
- `--input-dir`: directory containing exported FP16/FP32 OpenVINO IR model(s)
- `--output-dir`: optional; output directory for quantized model(s) (defaults to `<input-dir>_<precision>`; when `--precision both` is used, `_int8` and `_int4` suffixes are appended)
- `--layout`: optional; `auto` (default), `separate`, or `single`
- `--precision`: weight compression mode: `int8` (`int8_asym`), `int8_sym`, `int4` (`int4_sym`), `int4_asym`, or `both`
- `--components`: optional (separate layout only); list of component names to quantize (e.g. `vit`, `llm`, `vl_self_attention`, `state_encoder`, `action_encoder`, `dit`, `dit_fused`, `action_decoder`); unselected components are copied as FP16/FP32
- `--group-size`: channel group size for INT4 quantization (default: `128`)
- `--ratio`: ratio of layers compressed to INT4 vs backup precision (default: `1.0`)
- `--verify`: optional; run an OpenVINO accuracy check (quantized IR vs source IR) after compression
- `--verify-device`: optional; OpenVINO device for `--verify` (default: `CPU`)

Examples (`uv`):
```bash
# Quantize Separate-OV models to both INT8 and INT4 with accuracy verification
uv run python scripts/deployment/quantize_ov_n1d7.py \
  --input-dir ~/openvino_models/libero_full_direct_optimal \
  --precision both \
  --verify

# Quantize Single-OV model to INT8 only
uv run python scripts/deployment/quantize_ov_n1d7.py \
  --input-dir ~/openvino_models/libero_single_direct_ov_optimal \
  --output-dir ~/openvino_models/libero_single_int8 \
  --precision int8 \
  --verify
```

## Run Pipeline
### Inference Benchmarking
Run the `run_base_single_ov_inference.py` script to benchmark the single-OV policy inference pipeline, which includes preprocessing, model inference, and postprocessing.

```bash
uv run python scripts/deployment/run_base_single_ov_inference.py \
  --ov-model-dir ~/openvino_models/libero_single_direct_ov_optimal \
  --embodiment-tag LIBERO_PANDA \
  --num-samples 10 \
  --device GPU \
  --static-shape
```

**Arguments:**
- `--ov-model-dir`: directory containing exactly one merged single-OV XML model
- `--embodiment-tag LIBERO_PANDA`: embodiment configuration to use for dummy input generation and inference
- `--dataset-path`: optional; path to a LeRobot dataset (e.g., `demo_data/libero_demo`) to evaluate on a real sample instead of dummy input
- `--traj-idx`: optional; trajectory index to load when `--dataset-path` is provided (default: `0`)
- `--video-backend`: optional; video decoding backend when `--dataset-path` is provided (`decord`, `torchvision_av`, or `torchcodec`, default: `torchcodec`)
- `--num-samples`: optional; number of timed inference iterations, default `10`
- `--device GPU`: run OpenVINO inference on the GPU plugin
- `--static-shape`: optional; reshape the single OpenVINO model to the actual input shapes before compilation

Run the `run_base_ov_inference.py` script to benchmark the multi-component full policy inference pipeline, which includes preprocessing, model inference, and postprocessing.

```bash
uv run python scripts/deployment/run_base_ov_inference.py \
  --ov-model-dir ~/openvino_models/libero_full_direct_optimal \
  --embodiment-tag LIBERO_PANDA \
  --num-samples 10 \
  --device GPU \
  --static-shape \
  --use-fused-dit \
  --full-ov
```

To evaluate on a real LeRobot dataset sample and compare the Separate-OV output against the original PyTorch model (`cosine`, `MAE`, `MSE`, `max_abs`):
```bash
uv run python scripts/deployment/run_base_ov_inference.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10/ \
  --dataset-path demo_data/libero_demo/ \
  --traj-idx 0 \
  --ov-model-dir ~/openvino_models/libero_full_direct_optimal \
  --embodiment-tag LIBERO_PANDA \
  --device GPU \
  --static-shape \
  --use-fused-dit \
  --full-ov \
  --verify-pytorch
```

**Arguments:**
- `--ov-model-dir`: directory containing the exported multi-component OpenVINO IR files
- `--embodiment-tag LIBERO_PANDA`: embodiment configuration to use for dummy input generation and inference
- `--dataset-path`: optional; path to a LeRobot dataset (e.g., `demo_data/libero_demo`) to evaluate on a real sample instead of dummy input
- `--traj-idx`: optional; trajectory index to load when `--dataset-path` is provided (default: `0`)
- `--video-backend`: optional; video decoding backend when `--dataset-path` is provided (`decord`, `torchvision_av`, or `torchcodec`, default: `torchcodec`)
- `--verify-pytorch`: optional; run an extra comparison between Separate-OV output and the original PyTorch model output (requires `--model-path` with PyTorch weights)
- `--num-samples 10`: run 10 timed inference iterations
- `--device GPU`: run OpenVINO inference on the GPU plugin (`CPU`, `GPU`, `NPU`, or `AUTO`)
- `--static-shape`: optional; reshape each OV component to static shapes captured from the first inference call before compilation (required for `NPU`)
- `--hybrid-npu-gpu`: optional; offload Backbone + State Encoder (`vit`, `llm`, `vl_self_attention`, `state_encoder`) to `NPU` while keeping `dit_fused` on `GPU`
- `--npuw`: optional; compile the `llm` component on `NPU` using NPUW graph folding (`NPU_USE_NPUW=YES`, `NPUW_DEVICES=NPU`, `NPUW_FOLD=YES`, `NPUW_CWAI=YES`) for ~4x faster compilation
- `--component-devices`: optional; custom per-component device mapping (e.g., `vit=NPU,llm=NPU,vl_self_attention=NPU,state_encoder=NPU,dit_fused=GPU`)
- `--use-fused-dit`: optional; use the fused DiT IR when `dit_fused_*.xml` is present. If it is missing, the runtime falls back to the non-fused 3-component action-head path when those files are available
- `--full-ov`: enable the full OpenVINO path for ViT, LLM, VL self-attention, and action head

### Intel NPU, Hybrid (NPU + GPU), and NPUW Evaluation
You can run all 5 Separate-OV components on Intel NPU (`--device NPU --static-shape`), or use **Hybrid NPU + GPU** placement (`--hybrid-npu-gpu`) with **NPUW** graph folding (`--npuw`) on the LLM component:

```bash
# Run all 5 Separate-OV components on Intel NPU
uv run python scripts/deployment/run_base_ov_inference.py \
  --ov-model-dir ~/openvino_models/libero_full_direct_optimal \
  --embodiment-tag LIBERO_PANDA \
  --device NPU \
  --static-shape \
  --use-fused-dit \
  --full-ov

# Run Hybrid NPU+GPU (Backbone + State Encoder on NPU, Fused DiT on GPU) with NPUW enabled for LLM
uv run python scripts/deployment/run_base_ov_inference.py \
  --ov-model-dir ~/openvino_models/libero_full_direct_optimal \
  --embodiment-tag LIBERO_PANDA \
  --device NPU \
  --static-shape \
  --use-fused-dit \
  --full-ov \
  --hybrid-npu-gpu \
  --npuw
```

To reproduce the standalone **Standard NPU vs. NPUW** compiler benchmark (`NPU_USE_NPUW="YES"`, `NPUW_DEVICES="NPU"`, `NPUW_FOLD="YES"`, `NPUW_CWAI="YES"`) and per-component GPU vs. NPU latency/accuracy breakdown across FP16, INT8, and INT4:

```bash
# Compare Standard NPU compiler vs. NPUW on the LLM component (FP16 / INT8 / INT4)
uv run python scripts/deployment/benchmark_npu_and_npuw.py \
  --mode npuw \
  --fp16-dir ~/openvino_models/libero_full_direct_optimal \
  --int8-dir ~/openvino_models/libero_full_direct_optimal_int8 \
  --int4-dir ~/openvino_models/libero_full_direct_optimal_int4

# Benchmark all 5 Separate-OV components individually on GPU and NPU
uv run python scripts/deployment/benchmark_npu_and_npuw.py \
  --mode all \
  --fp16-dir ~/openvino_models/libero_full_direct_optimal \
  --int8-dir ~/openvino_models/libero_full_direct_optimal_int8 \
  --int4-dir ~/openvino_models/libero_full_direct_optimal_int4
```

### LIBERO Trajectory Evaluation & Video Rendering
Use `evaluate_and_render_libero_video.py` to evaluate PyTorch FP32, Separate-OV (GPU FP16/INT8/INT4, NPU FP16), and Hybrid (NPU Backbone + GPU DiT) on `demo_data/libero_demo` trajectories, save summary metrics to `/tmp/libero_demo_eval_summary.json`, and render an accuracy comparison MP4 (`../libero_demo_ov_accuracy.mp4`):

```bash
uv run python evaluate_and_render_libero_video.py
```

> **Note:** For LIBERO closed-loop simulation setup (`gr00t/eval/sim/LIBERO/setup_libero.sh`), `mujoco==2.3.7` is pinned in the setup script.
