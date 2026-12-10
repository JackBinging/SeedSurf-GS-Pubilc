<!--
Public README draft. Keep assets/ beside this Markdown file when
copying it into a separate repository as README.md. Commands run from the code
repository root, not from this documentation directory.

Organization follows VCAR (overview, usage, repository layout), the original
3D Gaussian Splatting repository (paper introduction and folded arguments),
and SAGA (teaser and sequential installation/data/reconstruction/segmentation).
References:
https://github.com/DDKK0526/VCAR
https://github.com/graphdeco-inria/gaussian-splatting
https://github.com/Jumpat/SegAnyGAussians

Title and method description: SDAR_CVPR/config/constants.tex,
sections/00_abstract.tex, figures/teaser.tex, and figures/overview.tex.
Images: PNG exports of SDAR_CVPR/figures/assets/
fig01_rendering_extraction.pdf and fig02_method_overview.pdf, first page,
longest edge 2400 px. The paper sources were not modified.

Authors, affiliations, paper/project-page links, publication status, and the
project's BibTeX entry are intentionally omitted until confirmed.
-->

# SeedSurf-GS

**Seed-Guided Mask Alignment and Surface-Distance Regularization for 3D Gaussian Object Segmentation**

[Code](https://github.com/JackBinging/SeedSurf-GS) · [Overview](#overview) · [Installation](#installation) · [Data Preparation](#data-preparation) · [Usage](#usage) · [Citation](#citation)

This repository presents **SeedSurf-GS**, a framework for extracting objects with clean boundaries from reconstructed 3D Gaussian Splatting scenes. The implementation uses the project name **SDAR** and builds on RaDe-GS.

<p align="center">
  <img src="assets/fig01_rendering_extraction.png" alt="Accurate full-scene masks can coexist with boundary artifacts in extracted objects; surface-distance regularization constrains Gaussian extensions." width="100%">
</p>

**Figure 1. Boundary artifacts under occlusion.** Accurate rendered masks do not guarantee clean object extraction. Occlusion weakens image-space supervision on Gaussian extensions across object boundaries. Surface-distance regularization constrains these extensions in 3D space.

## Overview

SeedSurf-GS refines reconstructed Gaussian scenes for object segmentation. A seed-guided two-stage mask alignment strategy reconciles cross-view inconsistencies in SAM2 predictions, providing supervision masks and coarse object segmentation. Boundary refinement combines contribution supervision with surface-distance regularization: contribution supervision suppresses erroneous foreground–background rendering contributions, while depth-derived surface support constrains Gaussian extensions whose image-space supervision is weakened by occlusion.

<p align="center">
  <img src="assets/fig02_method_overview.png" alt="SeedSurf-GS pipeline: scene reconstruction, seed-guided mask alignment, contribution supervision, surface-distance regularization, and object extraction." width="100%">
</p>

**Figure 2. Method overview.** Starting from a reliable seed view, mask alignment filters inconsistent predictions and recovers additional masks through projection-guided re-prompting. Contribution supervision and surface-distance regularization then refine object boundaries using aligned masks and depth-derived surface support.

## Installation

### Requirements

- Linux with an NVIDIA CUDA GPU.
- Python 3.10.
- PyTorch 2.4.1 with CUDA 11.8, specified in `requirements/requirements.txt`.
- A CUDA 11.8 toolkit and C++ compiler for building the local extensions.

Clone the code repository and install the dependencies:

```bash
git clone https://github.com/JackBinging/SeedSurf-GS.git
cd SeedSurf-GS

conda create -n sdar python=3.10 -y
conda activate sdar

pip install -r requirements/requirements.txt
pip install --no-build-isolation \
    ./submodules/simple-knn \
    ./submodules/rade-diff-gaussian-rasterization \
    ./submodules/warp-patch-ncc \
    ./submodules/fused-ssim
python submodules/sam2/build_extension.py
```

### SAM2 Checkpoint

Download the [SAM2 Hiera-L checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) and place it at:

```text
submodules/sam2/checkpoints/sam2_hiera_large.pt
```

<details>
<summary>Optional: SAM3 annotation</summary>

The annotation interface also supports SAM3. Install its dependencies in a separate environment:

```bash
conda create -n sam3 python=3.12 -y
conda run -n sam3 python -m pip install -r requirements/requirements-sam3.txt
```

Download the checkpoint from [facebook/sam3](https://huggingface.co/facebook/sam3) and place it at `submodules/sam3/checkpoints/sam3.pt`.

Launch the interface from the `sdar` environment:

```bash
conda activate sdar
python tools/sam_app.py --sam3 --port 7860
```

For an environment outside the default search locations, add `--sam3-python /path/to/sam3/bin/python`. SAM3 masks are saved under `sam3_mask/`; pass `--mask-source sam3_mask` to the alignment command below. Aligned masks are still written to `consistency_mask/`.

</details>

## Data Preparation

The paper evaluates SeedSurf-GS on **3D-OVS**, **LERF-Mask**, and **NVOS**. Download the scene data and arrange it as follows:

| Dataset | Download | CLI name | Example scene directory |
| --- | --- | --- | --- |
| 3D-OVS | [Dataset](https://drive.google.com/drive/folders/1kdV14Gu5nZX6WOPbccG7t7obP_aXkOuC) | `3dovs` | `data/3D-OVS/scene/bed/` |
| LERF-Mask | [Figurines](https://huggingface.co/mqye/Gaussian-Grouping/resolve/main/data/lerf_mask/figurines.zip), [Ramen](https://huggingface.co/mqye/Gaussian-Grouping/resolve/main/data/lerf_mask/ramen.zip), [Teatime](https://huggingface.co/mqye/Gaussian-Grouping/resolve/main/data/lerf_mask/teatime.zip) | `lerf_mask` | `data/lerf_mask/scene/figurines/` |
| NVOS | [Dataset](https://www.dropbox.com/sh/sdgr4mewkhjsg00/AACIKecIwzCHCGma5kkKyLTpa?dl=0) | `nvos` | `data/nvos-data/scene/llff/frontface/fern/` |

```text
data/
├── 3D-OVS/
│   └── scene/
│       └── bed/
│           ├── images/
│           └── sparse/0/
│               ├── cameras.bin
│               ├── images.bin
│               └── points3D.bin
├── lerf_mask/
│   └── scene/
│       ├── figurines/
│       ├── ramen/
│       └── teatime/
└── nvos-data/
    └── scene/llff/frontface/
        ├── fern/
        └── flower/
```

Each scene requires RGB images and COLMAP camera/point data. Keep the supplied LERF-Mask `images_train/`, `object_mask/`, and `test_mask/` directories. When `images_train/` is available, annotation and object extraction use its training frames.

## Usage

The following example extracts the `camera` object from the `3dovs/bed` scene. Run all commands from the code repository root with the `sdar` environment active. Use `CUDA_VISIBLE_DEVICES=0` to select a GPU when needed.

### 1. Reconstruct the Scene

```bash
python main.py fit --dataset 3dovs --scene bed
```

Reconstruction runs for 30,000 steps by default and resumes an existing checkpoint automatically. Outputs are saved under `data/3D-OVS/reconstruction/bed/radegs/`. You may skip this step if a complete compatible RaDe-GS reconstruction is already available.

For 3D-OVS, the default reconstruction resizes images to a maximum width of 1600 pixels. NVOS and LERF-Mask retain the input image resolution.

### 2. Annotate and Propagate Masks

```bash
python tools/sam_app.py --port 7860
```

Open `http://127.0.0.1:7860`, select the scene, enter `camera` as the object name, and provide point or box prompts in a seed view. Confirm the segmentation, propagate it to other views, and save the masks.

SAM2 masks and prompt metadata are saved under:

```text
data/3D-OVS/segmentation/bed/sam_mask/camera/
```

### 3. Align Multi-View Masks

```bash
python gaussian_mask_align.py \
    --dataset 3dovs --scene bed --object camera
```

Seed-guided alignment filters inconsistent masks and uses projection-guided SAM2 re-prompting to recover additional supervision. The aligned masks are saved under `data/3D-OVS/segmentation/bed/consistency_mask/camera/`. Omit `--object` to align all saved objects in the scene.

### 4. Extract the Object

```bash
python run_segmentation.py \
    --dataset 3dovs --scene bed --object camera \
    --output outputs/bed_camera
```

The command reads `consistency_mask/` by default and refines the scene for 1,000 steps using contribution supervision and surface-distance regularization. Foreground and background Gaussians are exported separately:

```text
outputs/bed_camera/
├── vote/
├── voxelization/
├── training/
│   ├── foreground.ply
│   ├── background.ply
│   └── renders/
└── run.log
```

<details>
<summary>Common extraction arguments</summary>

| Argument | Default | Description |
| --- | --- | --- |
| `--step` | `1000` | Number of refinement updates. |
| `--mask-source` | `consistency_mask` | Input supervision masks. |
| `--mask-weight` | `0.5` | Contribution-supervision weight. |
| `--occ-weight` | `10` | Surface-distance regularization weight in the default OCC mode. |
| `--render-split` | `all` | Camera split to export: `all`, `train`, or `val`. |
| `--save-vote-renders` | Off | Also export the initial voting renderings. |
| `--eval` | Off | Run paired refinements without and with OCC; this option does not compute benchmark scores. |
| `--resume` | Off | Validate inputs and reuse completed stages; interrupted refinement restarts from the source reconstruction. |

For the complete argument list:

```bash
python run_segmentation.py --help
```

</details>

<details>
<summary>Extract all saved objects in one scene</summary>

The implementation also provides joint refinement for all saved objects in a scene:

```bash
python gaussian_mask_align.py --dataset 3dovs --scene bed
python run_segmentation.py \
    --dataset 3dovs --scene bed --all_object \
    --output outputs/bed_all_objects
```

The joint output includes `ply/scene.ply`, `ply/background.ply`, and `ply/objects/<object>/foreground.ply` for each target.

</details>

### 5. View the Results

```bash
# Reconstructed scene
python tools/viewer.py data/3D-OVS/reconstruction/bed/radegs --port 8080

# Extracted object and background
python tools/viewer.py outputs/bed_camera --segment --port 8080
```

Open `http://127.0.0.1:8080`. The viewer supports RGB, depth, and normal visualization, Gaussian selection and editing, and image/video export. Run the two commands separately, or use different ports to keep both viewers open.

## Batch Processing

The batch scripts follow the same reconstruction, alignment, and extraction stages:

```bash
bash scripts/batch_reconstruction.sh --dataset 3dovs
bash scripts/batch_align.sh --dataset 3dovs
bash scripts/batch_segmentation.sh --dataset 3dovs \
    --output-root outputs/3dovs
```

Replace `3dovs` with `lerf_mask` or `nvos` for the other datasets. Use `--scene` to select scenes and `--object` to select targets. Add `--all_object` to the segmentation script for one joint refinement run per scene.

## Repository Layout

```text
SeedSurf-GS/
├── main.py                    # Unified entry point and scene reconstruction
├── gaussian_mask_align.py     # Seed-guided multi-view mask alignment
├── run_segmentation.py        # Gaussian object refinement and extraction
├── RaDe-GS/internal/          # Reconstruction, training, and rendering backend
├── utils/
│   ├── alignment/             # Multi-view alignment implementation
│   └── extraction/            # Voting, surface support, losses, and training
├── tools/
│   ├── sam_app.py             # SAM annotation and propagation interface
│   └── viewer.py              # Interactive Gaussian viewer
├── scripts/                   # Batch processing and experiment scripts
├── requirements/              # SDAR and optional SAM3 dependencies
└── submodules/                # Bundled components and CUDA extensions
```

## License

SDAR additions and modifications are available for educational, research, and non-profit use under the [project license](https://github.com/JackBinging/SeedSurf-GS/blob/main/LICENSE.md). Original components and model weights retain their respective licenses.

## Citation

The bibliographic entry for SeedSurf-GS will be added with the paper release. Please also cite the underlying reconstruction methods when using their implementations:

```bibtex
@misc{radegs,
  title={RaDe-GS: Rasterizing Depth in Gaussian Splatting},
  author={Zhang, Baowen and Fang, Chuan and Shrestha, Rakesh and Liang, Yixun and Long, Xiaoxiao and Tan, Ping},
  howpublished={\url{https://github.com/HKUST-SAIL/RaDe-GS}}
}

@article{kerbl20233dgs,
  title={3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  author={Kerbl, Bernhard and Kopanas, Georgios and Leimkuehler, Thomas and Drettakis, George},
  journal={ACM Transactions on Graphics},
  volume={42},
  number={4},
  year={2023}
}
```

## Acknowledgements

This project builds upon [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS), [Gaussian Splatting Lightning](https://github.com/yzslab/gaussian-splatting-lightning), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [SAM2](https://github.com/facebookresearch/sam2), and [Viser](https://github.com/viser-project/viser). The optional annotation backend uses [SAM3](https://github.com/facebookresearch/sam3). We thank the authors for making their work available.
