<h1 align="center">One-Step Generalization in Continuous Flows<br>for Categorical Data</h1>

<div align="center">

**[Manan Agarwal](https://mananag007.github.io)**<sup>1</sup>, **[Jinwoo Kim](https://jw9730.github.io/)**<sup>2</sup>

<sup>1</sup>Carnegie Mellon University &nbsp; <sup>2</sup>KAIST
</div>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-B31B1B?style=flat&logo=arxiv)](https://arxiv.org/abs/2612.31842)

</div>

## Official Code Repository

<p align="center">
  <img src="figures/training-targets.png" width="90%" margin="0 auto" display="block">
</p>

**Training targets.** *Left:* Flow matching regresses onto a single sample $x_1$, so the target at a given $x_t$ is stochastic. *Middle:* Regressing onto the optimal denoiser $D^\star_t(x_t)$ instead averages over these samples and removes the stochasticity. *Right:* The optimal flow map $X^\star_{0,1}(x_0)$ jumps in a single step (dashed) to the endpoint of the probability flow ODE started at $x_0$ (solid).

## Abstract

Flow matching regresses a velocity field onto a finite training set, and the minimizer of that objective transports noise exactly onto the training points. Trained models nonetheless generalize, and prior work has attributed this gap to three sources: the **stochastic training target**, the **sampling dynamics**, and the **model**. These explanations were developed on images, which lie near a low-dimensional, locally connected manifold. Flow matching has only recently been shown to be effective on categorical data such as text and protein sequences, which under a one-hot embedding lies on a finite set of isolated points, and it is unclear whether and why it generalizes there.

We study this question on discrete supports such as permutations and bracket languages, analyzing flow matching along several key axes. We derive the optimal denoiser in closed form and show that the flow map it induces is a lookup table, sending every noise sample to one of the training points. A network regressed onto this optimal flow map still produces novel, valid samples in a ***single*** step, without integrating an ODE, so neither the stochastic target nor the sampler accounts for its generalization. Finally, at matched architecture and compute, we show that flow matching stops memorizing at up to **10× less data than masked diffusion** and **100× less than autoregression**.

<p align="center">
  <img src="figures/paradigm-comparison.png" width="90%" margin="0 auto" display="block">
</p>

**Flow matching generalizes first.** Final memorization against $|\mathcal{D}|$ for autoregressive (AR), masked diffusion (MDLM) and flow matching (FLM) models at fixed architecture, parameter count and training steps.

Please refer to our [paper](https://github.com/MananAg007/flm_memorization) for more details on method and results.

## How to Run

### Install Dependencies

```bash
pip install torch>=2.3.0
pip install -r requirements.txt
# Install flash-attn separately matching your python / torch version (see https://github.com/Dao-AILab/flash-attention/releases)
pip install flash-attn==2.8.3 --no-build-isolation
```

Our DiT backbone supports `torch.compile` with `max-autotune` for faster training. Enable it via:

```bash
export DIT_USE_COMPILE=TRUE
```

### Datasets

Each distribution is a fixed pool of distinct sequences drawn uniformly from its support. A run with training-set size $|\mathcal{D}|$ trains on the first $|\mathcal{D}|$ rows of the pool, so training sets are nested across $|\mathcal{D}|$.

```bash
# Palindromes, permutations and Dyck-K words of length 16 (AR, MDLM, FLM)
python scripts/build_dataset.py palindrome --length 16 --v 16 --pool-size 1000000 --cache-dir /path/to/datasets/palindrome
python scripts/build_dataset.py permutation --n 16 --pool-size 1000000 --cache-dir /path/to/datasets/permutation
python scripts/build_dataset.py dyck --length 16 --k 8 --pool-size 1000000 --cache-dir /path/to/datasets/dyck

# Length 10 (FLM-D*, FLM-X*)
python scripts/build_dataset.py palindrome --length 10 --v 16 --pool-size 100000 --cache-dir /path/to/datasets/palindrome
python scripts/build_dataset.py permutation --n 10 --pool-size 1000000 --cache-dir /path/to/datasets/permutation
python scripts/build_dataset.py dyck --length 10 --k 8 --pool-size 100000 --cache-dir /path/to/datasets/dyck
```

### Training

Set `DATA_DIR`, `SAVE_DIR` and the training-set size `D` at the top of each script. All scripts train an 8 × 512 DiT on one GPU with batch size 1024 for 100k steps.

| Model  | Description                                       | Palindrome | Permutation | Dyck-K |
| ------ | ------------------------------------------------- | ---------- | ----------- | ------ |
| AR     | Autoregressive                                    | [script](scripts/ar/train/palindrome.sh)    | [script](scripts/ar/train/permutation.sh)    | [script](scripts/ar/train/dyck.sh)    |
| MDLM   | Masked diffusion                                  | [script](scripts/mdlm/train/palindrome.sh)  | [script](scripts/mdlm/train/permutation.sh)  | [script](scripts/mdlm/train/dyck.sh)  |
| FLM    | Flow matching                                     | [script](scripts/flm/train/palindrome.sh)   | [script](scripts/flm/train/permutation.sh)   | [script](scripts/flm/train/dyck.sh)   |
| FLM-D* | Flow matching on the optimal denoiser             | [script](scripts/flm_d/train/palindrome.sh) | [script](scripts/flm_d/train/permutation.sh) | [script](scripts/flm_d/train/dyck.sh) |
| FLM-X* | One-step flow map on the optimal flow map         | [script](scripts/flm_x/train/palindrome.sh) | [script](scripts/flm_x/train/permutation.sh) | [script](scripts/flm_x/train/dyck.sh) |

AR, MDLM and FLM use length 16, as in the paradigm comparison. FLM-D* and FLM-X* use length 10, where computing the optimal targets against the full training set stays cheap.

### Evaluation

Every 10k steps, each run generates 1,024 samples and logs to wandb:

| Metric             | Description                                                     |
| ------------------ | --------------------------------------------------------------- |
| `val/validity`     | Samples that belong to the support $\mathcal{S}$ (%)             |
| `val/memorization` | Valid samples that are in the training set $\mathcal{D}$, normalized so that uniform sampling from $\mathcal{S}$ scores 0 and sampling only training points scores 100 (%) |

## BibTeX

```bibtex
@misc{agarwal2026onestepgeneralizationcontinuousflows,
      title={One-Step Generalization in Continuous Flows for Categorical Data}, 
      author={Manan Agarwal and Jinwoo Kim},
      year={2026},
      eprint={2612.31842},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.31842}, 
}
```

## Contact

If you have any questions about the paper, code, or potential collaborations, please feel free to reach out to Manan Agarwal at `mananaga@cs.cmu.edu`.

---

## Acknowledgements

This codebase builds upon [FMLM+](https://github.com/MananAg007/posterior-refinement), [FMLM](https://github.com/david3684/flm), and [Duo](https://github.com/s-sahoo/duo).
