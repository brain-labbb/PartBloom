<div align="center">

# PartBloom

**Structure First. Details Bloom.**

</div>

PartBloom is an open-source agentic framework that uses LLMs (Gemini-4-Argon, GPT-6-Astra, Claude Opus 5.5) to construct part-level coarse proxies, then transforms them into detailed 3D assets through generative diffusion models. By combining the planning and structure-construction strengths of LLMs with the high-fidelity detail generation of diffusion models, PartBloom points to a possible future for 3D generation.

The current release is the **TRELLIS version**.

## News

- **[2026.12.07]** Our [paper](https://arxiv.org/abs/2612.11570) is now available on arXiv.
- **[2026.11.30]** 🚀 We released the **[full PartBloom pipeline](https://github.com/brain-labbb/PartBloom/releases/tag/v1.0.0)**.
- **[2026.10.22]** We released an **[early prototype](https://github.com/brain-labbb/PartBloom/releases/tag/v0.1.0)** of PartBloom.

## Overview

Given a single image, PartBloom works in two stages:

1. **Structure first: an LLM agent builds a part-level coarse proxy.**
   - TRELLIS first reconstructs the image into a 64³ occupancy, which serves as a measurable *shape target*.
   - A *Planner* decides the parts, splitting by function and independent motion, each with its full (amodal) extent; an *auditor* checks the decomposition before anything is built.
   - A *Builder* edits a shared 64³ voxel canvas one part at a time, with free-form tools (`polygon`, `brush`, `ellipsoid`, `move`, `clear`) and target tools (`target_fill`, `target_shell`, `target_trim`). Hidden and interior structure such as drawer boxes and the cavity behind a door is built too.
   - A *Reviewer* compares renders and a diff against the shape target with the input and triggers up to two repair rounds; a round that lowers the fit is rolled back.
2. **Details bloom: a diffusion model turns the proxy into a detailed 3D asset.**
   - The proxy is encoded by the TRELLIS sparse-structure VAE, partially noised and refined with image guidance (3 seeds), while part protection keeps the agent's part structure.
   - Part labels are transferred to the refined structure and one shared structured latent is sampled for the whole object.
   - Fused decoding gives every part a closed mesh: the visible surface comes from the whole-object decode, so parts meet without seams, and the interior comes from each part's own decode. A Reviewer picks the best seed, and one texture is baked for the whole object and split per part.

See [docs/pipeline.md](docs/pipeline.md) for the full pipeline and its parameters.

The agent stage is model-agnostic — switching providers is a config change. Results below use Gemini-4-Argon (medium), GPT-6-Astra (medium) and Claude Opus 5.5 (high).

## Roadmap

| Phase | Milestone | Deliverables | Status |
| --- | --- | --- | --- |
| 🚀 M0 | Project launch | This repository and qualitative comparisons | ✅ Done |
| 🧩 M1 | TRELLIS version | LLM part planning, coarse-proxy building tools, image-guided structure refinement, shared-SLat per-part decoding, and native texture export | ✅ Done |
| 📦 M2 | Code release | Pipeline code, prompts and configs | ✅ Done |
| 🦴 M3 | Rigging | Skeletons, skinning and animation for part-level assets | 🚧 In progress |
| 🌸 M4 | TRELLIS.2 version | Port the detail-blooming stage to the TRELLIS.2 backbone | 🔜 Planned |

> **Status legend:** ✅ Done · 🚧 Partial or in progress · 🔜 Planned

## Results

The benchmark has 14 single-image inputs: vehicles, mecha, creatures, statues, furniture, architecture and dioramas.

### Image-to-3D comparison

| Method | Description |
| --- | --- |
| PhysX-Omni | Official fine-tuned VLM directly predicts a voxel structure, which is decoded by TRELLIS (seed 1) |
| Direct Blender | An agent looks at the image and writes Blender Python directly: Gemini-4-Argon (Antigravity CLI), GPT-6-Astra (Codex), Claude Opus 5.5 (Claude Code) |
| **PartBloom** | Ours, with Gemini-4-Argon (medium), GPT-6-Astra (medium) and Claude Opus 5.5 (high) |

![image-to-3D comparison 1](assets/comparison_01.jpg)
![image-to-3D comparison 2](assets/comparison_02.jpg)
![image-to-3D comparison 3](assets/comparison_03.jpg)

### Part decomposition

PartBloom generates part-level assets natively. For the two segmentation baselines, TRELLIS first generates a 3D asset from the input image; SegviGen or PartLLM then splits that asset into parts. We label these pipelines **TRELLIS + SegviGen** and **TRELLIS + PartLLM**. Colors mark parts. PartLLM uses its general granularity.

![part comparison 1](assets/parts_white_01.jpg)
![part comparison 2](assets/parts_white_02.jpg)
![part comparison 3](assets/parts_white_03.jpg)

### Rigging

PartBloom outputs one mesh per functional, independently moving part, so its assets can be rigged directly. Click a GIF for the full video.

| Covered Wagon: drive and steer | Mech Boar: run cycle | Mecha: shield charge |
| :---: | :---: | :---: |
| [![Covered Wagon](assets/rigging/covered_wagon.gif)](assets/rigging/covered_wagon.mp4) | [![Mech Boar](assets/rigging/mech_boar.gif)](assets/rigging/mech_boar.mp4) | [![Mecha](assets/rigging/mecha.gif)](assets/rigging/mecha.mp4) |
| PartBloom + Claude Opus 5.5 | PartBloom + GPT-6-Astra | PartBloom + Claude Opus 5.5 |

## Getting started

### Setup

1. Clone the official [TRELLIS](https://github.com/microsoft/TRELLIS) into `vendor/TRELLIS` and [DINOv2](https://github.com/facebookresearch/dinov2) into `vendor/dinov2`:

```bash
git clone https://github.com/microsoft/TRELLIS vendor/TRELLIS
git -C vendor/TRELLIS checkout 193e0502b5cb3eb5997ec457d5340e95d09b158e
git -C vendor/TRELLIS submodule update --init trellis/representations/mesh/flexicubes
git clone https://github.com/facebookresearch/dinov2 vendor/dinov2
```

2. Download [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) → `weights/TRELLIS-image-large` and `dinov2_vitl14_reg4_pretrain.pth` → `weights/dinov2/`.
3. Create a GPU environment at `.venv/` following the TRELLIS installation (CUDA PyTorch, spconv, xformers or flash-attn, nvdiffrast, the Gaussian rasterizer, utils3d, xatlas, trimesh, opencv).
4. Install [Blender](https://www.blender.org/) 4.5 or newer and put `blender` on `PATH`.
5. Install CPU dependencies and verify:

```bash
pip install -r partbloom/requirements-cpu.txt
python partbloom/run.py doctor
python -m pytest -q partbloom/tests
```

Paths in `partbloom/configs/default.json` are relative to the repository root; override them with `--config my.json`, or set `PARTBLOOM_VENDOR` / `PARTBLOOM_WEIGHTS`.

6. Copy `partbloom/configs/api.example.json`, fill in your provider URL and API key, and pass it with `--api-config`. Supported `protocol` values are `responses`, `chat_completions`, `anthropic`, `generate_content` and `claude_code` (runs the local `claude` CLI; `base_url` and `api_key` are then unused placeholders).

### Run

```bash
python partbloom/run.py run \
  --image path/to/image.png \
  --api-config my_api.json --model claude-opus-5-5 --reasoning-effort medium \
  --out outputs/my_asset --gpu 0
```

`--gpu` accepts several devices (comma separated) to refine the 3 seeds in parallel. A full run writes `coarse/`, `refined_s1..3/`, `refined` (the selected seed), `textured/` (per-part GLBs and `assembly_textured.glb`) and `parts.png`. Add `--resume` to skip completed stages. Individual stages are available as `coarse`, `refine`, `redecode`, `texture` and `render`; see `python partbloom/run.py --help`.

### Project structure

```
partbloom/
├── run.py                 # CLI: run / coarse / refine / redecode / texture / render / doctor
├── configs/               # default.json (pipeline settings), api.example.json (provider)
├── prompts/definitions.py # Planner, auditor, Builder and Reviewer prompts and tool schemas
├── pipeline/
│   ├── reference_views.py     # TRELLIS reconstruction -> voxel target and reference sheet
│   ├── agent_runner.py        # Agent stage: plan, audit, build, review / repair
│   ├── voxel_engine.py        # 64³ voxel canvas and edit operations
│   ├── target_guidance.py     # voxel target alignment and fit scoring
│   ├── guided_part_pipeline.py# SS refinement, part protection, labels, shared SLat
│   ├── fused_decode.py        # fused per-part mesh decoding
│   ├── select_refinement.py   # Reviewer picks the best refinement seed
│   ├── texture_export.py      # whole-object texture bake, split per part
│   └── protocols/             # Responses, Chat Completions, Anthropic, Gemini, Claude Code
├── tools/                 # Blender renderers, resume an Agent run from API logs
└── tests/                 # CPU tests (no GPU or API needed)
docs/pipeline.md           # detailed pipeline description and parameters
```

## Acknowledgements

PartBloom builds on [TRELLIS](https://github.com/microsoft/TRELLIS). Baselines include [PhysX-Omni](https://github.com/ziangcao0312/PhysX-Omni), Direct Blender agents, SegviGen and PartLLM.

## License

PartBloom is released under the [MIT License](LICENSE). Its dependencies keep their own licenses: TRELLIS is MIT, and DINOv2 is Apache 2.0.
