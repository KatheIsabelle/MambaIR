# MambaIR: Practical Demonstration

Practical assignment for **Special Topics in Computing IV** (Tópicos Especiais em Computação IV), Federal University of Pelotas (UFPel).

- **Student:** Kathe Isabelle de Souza Beserra
- **Assigned paper:** Gu, A. & Dao, T. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752))
- **Practical application:** Guo, H. et al. *MambaIR: A Simple Baseline for Image Restoration with State-Space Model*, ECCV 2024 ([arXiv:2402.15648](https://arxiv.org/abs/2402.15648))
- **Original repository (reference and code authorship):** [github.com/csguoh/MambaIR](https://github.com/csguoh/MambaIR)
- **Presentation video:** [add video link here]

> **Authorship notice.** The model code, the pretrained weights and the original documentation belong to the MambaIR authors (Hang Guo, Jinmin Li, Tao Dai, Zhihao Ouyang, Xudong Ren and Shu-Tao Xia). This repository is a fork used to run and demonstrate their work. The original README is kept as [`README_ORIGINAL.md`](README_ORIGINAL.md).

## 1. What the assignment asked for

The goal was to show a model based on the assigned paper **actually running**, either with an own implementation or by adapting a third-party repository. Deliverables, all submitted through the university platform (e-Aula):

1. **Slides (PDF)** named `Nome_do_artigo_Pratico.pdf`, with the repository link on the cover.
2. **Presentation video** of at most **15 minutes**, showing the slides and a **live demonstration of the model running** (input, processing, output).
3. **Repository link** (this repository), visible on the slide cover and in the submission description.

Evaluation criteria (10 points):

| Criterion | Points |
|---|---|
| Practical demonstration of the model running | 3.5 |
| Command of the technique and of the code used | 2.5 |
| Clarity and didactics (within the time limit) | 2.0 |
| Quality of slides and repository (clear README, run instructions) | 1.0 |
| Compliance with the rules (15 min, file naming, repository link) | 1.0 |

## 2. What was done

I used the **official MambaIR code and pretrained weights**, with no training of my own, and focused on reproducing the published result and demonstrating inference on a consumer GPU.

1. Set up a reproducible environment (WSL2, conda, CUDA 11.7) and compiled the Mamba CUDA extensions.
2. Ran the **official test script** on the Set5 benchmark with the lightweight x4 model (`MambaIR_light4`).
3. Wrote a small **inference demo** (`demo_mambair.py`) that upscales an image 4x and shows bicubic, MambaIR and original side by side.
4. Compared the measured numbers with the paper's Table 4.

### Files added to this fork

| File | Purpose |
|---|---|
| `README.md` | This document |
| `README_ORIGINAL.md` | Original README of the MambaIR authors |
| `options/test/test_local_light4.yml` | Local test configuration (Set5 only, local paths) |
| `demo_mambair.py` | Inference demo: input, model, output, with timing and GPU memory |

Not included in the repository: pretrained weights, datasets and the test photo used in the video.

## 3. Results

Lightweight SR x4 on Set5 (5 images), Y channel, crop border 4:

| Source | PSNR (dB) | SSIM |
|---|---|---|
| This run (`test.py`) | 32.43 (32.4280) | 0.8977 |
| MambaIR-light, paper Table 4 | 32.42 | 0.8977 |
| SwinIR-light, paper Table 4 | 32.44 | 0.8976 |

The measured values match the published ones. MambaIR-light does not win on every dataset: SwinIR-light is slightly higher in PSNR on Set5 x4, while MambaIR-light has higher PSNR on Urban100 and Manga109 (Table 4).

Demo run (128x128 input to 512x512 output, RTX 3050): **5.14 s** on the first call (includes GPU initialization) and a **peak of 176 MB** of memory allocated by PyTorch. The model has 924,492 parameters.

## 4. How the code maps to the paper

| Paper (MambaIR) | Code (`basicsr/archs/mambair_arch.py`) |
|---|---|
| Residual State Space Group (RSSG) | `ResidualGroup` |
| Residual State Space Block (RSSB) | `VSSBlock` |
| Vision State Space Module (VSSM) with 2D selective scan | `SS2D` (4 scan directions, `K = 4`) |
| Convolution + channel attention | `CAB` |
| Learnable skip scales `s` and `s'` | `skip_scale` and `skip_scale2` |

The selective scan is imported from the original Mamba package: `from mamba_ssm.ops.selective_scan_interface import selective_scan_fn`.

The light x4 model used here has 4 groups of 6 blocks (24 RSSBs), 60 channels, `d_state` 10 and a PixelShuffle reconstruction head.

## 5. Environment used

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 (driver 610.60 on Windows) |
| OS | Windows + WSL2 (Ubuntu 22.04) |
| Python | 3.8.18 (from the repository's `environment.yaml`) |
| PyTorch | 2.0.1 with CUDA 11.7 |
| CUDA toolkit | 11.7, installed inside conda (only `nvcc`, for compiling) |
| Mamba libraries | `causal-conv1d==1.0.0`, `mamba-ssm==1.0.1` |

## 6. How to reproduce

**1. Clone and create the environment** (inside WSL2 or Linux with an NVIDIA GPU):

```bash
git clone https://github.com/<your-username>/MambaIR.git
cd MambaIR
grep -v -e "causal-conv1d" -e "mamba-ssm" environment.yaml > environment_base.yaml
conda env create -f environment_base.yaml
conda activate mambair
```

**2. Install `nvcc` 11.7 and compile the Mamba extensions:**

```bash
conda install -y -c "nvidia/label/cuda-11.7.0" cuda-toolkit
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
nvcc --version        # should report release 11.7
MAX_JOBS=2 pip install causal-conv1d==1.0.0 --no-build-isolation
MAX_JOBS=2 pip install mamba-ssm==1.0.1 --no-build-isolation
```

**3. WSL2 only: make `libcuda` visible to cuDNN:**

```bash
ln -sf /usr/lib/wsl/lib/libcuda.so.1 $CONDA_PREFIX/lib/libcuda.so
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

**4. Download weights and data** using the links in the [original README](README_ORIGINAL.md):

- `MambaIR_light4` weights saved as `experiments/pretrained_models/MambaIR_light4.pth`
- the SR test sets (Set5, Set14, BSD100, Urban100, Manga109) extracted to `datasets/SR/`, so that `datasets/SR/Set5/HR` and `datasets/SR/Set5/LR_bicubic/X4` exist

**5. Edit the paths** in `options/test/test_local_light4.yml` (`dataroot_gt`, `dataroot_lq` and `pretrain_network_g`) to match your machine.

**6. Run the official test:**

```bash
PYTHONPATH=. python basicsr/test.py -opt options/test/test_local_light4.yml
```

It prints PSNR and SSIM for Set5 and saves the restored images under `results/`.

**7. Run the inference demo:**

```bash
# upscale a low-resolution image 4x
python demo_mambair.py --input datasets/SR/Set5/LR_bicubic/X4/babyx4.png --output demo_baby.png

# take a high-resolution image, downscale it 4x, restore it and compare with the original
python demo_mambair.py --input <image> --simulate --output demo_result.png
```

Use images of up to roughly 512 px per side to keep memory low. The output shows **Bicubic x4**, **MambaIR x4** and, with `--simulate`, the **original**, and the script prints the input and output sizes, the inference time and the peak GPU memory.

## 7. Problems found and fixes

| Problem | Cause and fix |
|---|---|
| WSL2 would not start (`HCS_E_HYPERV_NOT_INSTALLED`) | Virtualization was disabled in the BIOS. Enable it (Intel VT-x or AMD SVM) and the Virtual Machine Platform in Windows |
| `libcuda.so` / `libcudnn` not found at first run | Symlink inside the conda environment and `LD_LIBRARY_PATH` pointing to `/usr/lib/wsl/lib` (step 3) |
| `No module named 'torch'` | The `mambair` environment was not active: `conda activate mambair` |
| `No module named 'basicsr'` | Run with the `PYTHONPATH=.` prefix |

## 8. Limitations

- Pretrained weights only; no training was done in this work.
- Quantitative test on 5 images (Set5) and qualitative demos on a few images.
- Requires an NVIDIA GPU and compilation of CUDA extensions.

## 9. Citation and credits

If you use this work, cite the original papers:

```bibtex
@inproceedings{guo2024mambair,
    title={MambaIR: A Simple Baseline for Image Restoration with State-Space Model},
    author={Guo, Hang and Li, Jinmin and Dai, Tao and Ouyang, Zhihao and Ren, Xudong and Xia, Shu-Tao},
    booktitle={ECCV},
    year={2024}
}

@article{gu2023mamba,
    title={Mamba: Linear-Time Sequence Modeling with Selective State Spaces},
    author={Gu, Albert and Dao, Tri},
    journal={arXiv preprint arXiv:2312.00752},
    year={2023}
}
```

The original code builds on [BasicSR](https://github.com/XPixelGroup/BasicSR), [ART](https://github.com/gladzhang/ART) and [VMamba](https://github.com/MzeroMiko/VMamba). This project keeps the original [Apache 2.0 license](LICENSE).
