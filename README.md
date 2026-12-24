# RAMM: Retrieval-Augmented Multimodal Model for Fake News Detection

<p align="center">
  <b>Retrieval-Augmented Multimodal Model for Cross-Domain Fake News Detection</b>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#method">Method</a> •
</p>


## Overview

**RAMM** is a retrieval-augmented multimodal framework for fake news detection. It is designed for **multi-modal**  scenarios where a target news item should not be judged in isolation. Instead, RAMM retrieves related multimodal instances and high-level narrative neighbors, then uses them to improve veracity prediction. RAMM therefore combines:

1. **MLLM Backbone**: extracts multimodal representations from text-image news samples.
2. **SRA: Semantic Representation Alignment**: retrieves demonstration samples through multimodal image/text similarity and reformulates prediction as analogy-based reasoning.
3. **ANA: Abstract Narrative Alignment**: extracts core narratives, retrieves in-domain and out-of-domain homogeneous narrative neighbors, and constructs stronger positive references.
4. **CIBL: Common Information Bottleneck Loss**: jointly performs alignment, reconstruction, and compression to preserve useful common narrative signals while reducing noisy domain-specific shortcuts.

This repository provides a reproduction-oriented implementation of the RAMM pipeline, including narrative extraction, multimodal retrieval, abstract-narrative retrieval, model training, evaluation, and checkpoint saving.

---

## Method

## Repository Structure

```text
RAMM/
├── README.md
├── finefake/
│   ├── README.md
│   ├── SSR-finefake.py
│   ├── api-finefake.py
│   ├── console.log
│   ├── evaluation.py
│   ├── inference.log
│   ├── nara.py
│   ├── run.sh
│   ├── runlog.py
│   └── train.py
├── weibo/
└── weibo21/
```

All three dataset directories follow the same organizational structure.

## File Descriptions

```text
├── api-finefake.py / api-weibo.py / api-weibo21.py
│   └── Extract core narratives using LLM via API.
│
├── SSR-finefake.py / SSR-weibo.py / SSR-weibo21.py
│   └── Retrieve semantically similar demonstrations using CLIP-based image-text similarity.
│
├── nara.py
│   └── Retrieve in-domain and out-of-domain narrative neighbors using text embeddings.
│
├── train.py
│   └── Train and evaluate RAMM with MLLM, SRA, ANA, and CIBL.
│
├── evaluation.py
│   └── Evaluate domain-wise Accuracy and F1-score.
│
├── run.sh
│   └── Configure experimental hyperparameters and launch model training.
│
├── runlog.py
│   └── Record training progress, inference metrics.
│
├── console.log
│   └── Store complete console outputs during training and evaluation.
│
└── inference.log
    └── Record epoch-wise evaluation metrics and domain-wise results.
```
To facilitate the reproduction of RAMM with limited computational
resources, we provide training and inference logs using Qwen2-1.5B-Instruct
and Llama-3.2-1B as lightweight language model backbones.

Both configurations can be trained and evaluated on  NVIDIA GeForce RTX 4090 GPUs.

The test accuracy on the three datasets is reported below.

| Dataset | Accuracy (%) |
|---------|:------------:|
| FineFake | 82.26 |
| Weibo | 96.52 |
| Weibo21 | 96.92 |

## Author Correction Notice on Figure 5 and Section 5.7 (RQ6)



> [!IMPORTANT]
> All six panels of Figure 5 in the published paper are
> simulated illustrations. We used normalized between-class
> separation (B/R) and the silhouette coefficient (SC) to guide
> the simulation. However, during the preparation of the
> manuscript, we inadvertently omitted this clarification
> from both the figure caption and Section 5.7. As a result,
> the simulated points were presented as actual t-SNE
> projections of learned features.
>
> We sincerely apologize for this oversight and for any
> confusion or misunderstanding it may have caused.

The affected panels cover RAMM, DAMMFND, and MDFEND on
Weibo and Weibo-21.


We separately report follow-up analyses of the original
feature representations and their two-dimensional and
three-dimensional t-SNE projections for RAMM-7B,
RAMM-1.5B, DAMMFND, and MDFEND.

These analyses are accompanied by their experimental
settings, quantitative results.

**We are in contact with ACM, the publisher, to request
a formal correction of the published record.**

### Reading the tables

| Measure | Definition | Direction |
| --- | --- | --- |
| W/R | Mean Euclidean distance of each sample to its own class centroid, divided by the global root-mean-square radius | Lower means tighter classes |
| B/R | Euclidean distance between the two class centroids, divided by the same radius | Higher means greater relative separation |
| SC | Mean sample silhouette using Euclidean distances and reference classes | Higher means better separation relative to within-class distances |

R is the root mean square of sample distances to the overall centroid, recomputed in each space. The mean for W weights every example equally. For SC, each sample contributes `(b − a) / max(a, b)`, where a is its mean distance to the other members of its class and b is its mean distance to the other class. A zero denominator contributes zero.

### RAMM-7B and baselines

Projection settings · perplexity 100 · maximum 3,000 iterations

#### Original features

| Dataset | Model | Dimensions | W/R ↓ | B/R ↑ | SC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Weibo | MDFEND | 320 | 0.9546 | 0.5022 | 0.0636 |
| Weibo | DAMMFND | 960 | 0.6224 | 1.4766 | 0.4376 |
| Weibo | RAMM-7B | 3584 | 0.4386 | 1.6945 | 0.6248 |
| Weibo-21 | MDFEND | 320 | 0.9087 | 0.5926 | 0.0835 |
| Weibo-21 | DAMMFND | 960 | 0.7358 | 1.2837 | 0.3325 |
| Weibo-21 | RAMM-7B | 3584 | 0.5472 | 1.6092 | 0.5514 |

#### 2D t-SNE

| Dataset | Model | Dimensions | W/R ↓ | B/R ↑ | SC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Weibo | MDFEND | 2 | 0.7829 | 1.0126 | 0.2464 |
| Weibo | DAMMFND | 2 | 0.4744 | 1.6778 | 0.5666 |
| Weibo | RAMM-7B | 2 | 0.4031 | 1.7539 | 0.6433 |
| Weibo-21 | MDFEND | 2 | 0.7921 | 0.9520 | 0.2399 |
| Weibo-21 | DAMMFND | 2 | 0.5120 | 1.6308 | 0.5400 |
| Weibo-21 | RAMM-7B | 2 | 0.4019 | 1.7599 | 0.6547 |


#### 3D t-SNE

| Dataset | Model | Dimensions | W/R ↓ | B/R ↑ | SC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Weibo | MDFEND | 3 | 0.8553 | 0.8508 | 0.1765 |
| Weibo | DAMMFND | 3 | 0.5047 | 1.6504 | 0.5408 |
| Weibo | RAMM-7B | 3 | 0.4346 | 1.7292 | 0.6235 |
| Weibo-21 | MDFEND | 3 | 0.8062 | 0.9384 | 0.2257 |
| Weibo-21 | DAMMFND | 3 | 0.5803 | 1.5556 | 0.4829 |
| Weibo-21 | RAMM-7B | 3 | 0.4398 | 1.7277 | 0.6200 |

### RAMM-1.5B and baselines

Projection settings · perplexity 30 · maximum 1,500 iterations

#### Original features

| Dataset | Model | Dimensions | W/R ↓ | B/R ↑ | SC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Weibo | MDFEND | 320 | 0.954599 | 0.502207 | 0.063640 |
| Weibo | DAMMFND | 960 | 0.622352 | 1.476605 | 0.437593 |
| Weibo | RAMM-1.5B | 1536 | 0.559059 | 1.584500 | 0.520738 |
| Weibo-21 | MDFEND | 320 | 0.908657 | 0.592576 | 0.083492 |
| Weibo-21 | DAMMFND | 960 | 0.735754 | 1.283693 | 0.332467 |
| Weibo-21 | RAMM-1.5B | 1536 | 0.471786 | 1.693710 | 0.601301 |

#### 2D t-SNE

| Dataset | Model | Dimensions | W/R ↓ | B/R ↑ | SC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Weibo | MDFEND | 2 | 0.778734 | 1.011046 | 0.236827 |
| Weibo | DAMMFND | 2 | 0.492703 | 1.656354 | 0.549432 |
| Weibo | RAMM-1.5B | 2 | 0.465503 | 1.705789 | 0.599354 |
| Weibo-21 | MDFEND | 2 | 0.777429 | 1.017872 | 0.253289 |
| Weibo-21 | DAMMFND | 2 | 0.531288 | 1.604792 | 0.514548 |
| Weibo-21 | RAMM-1.5B | 2 | 0.420188 | 1.753413 | 0.639115 |

#### 3D t-SNE

| Dataset | Model | Dimensions | W/R ↓ | B/R ↑ | SC ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Weibo | MDFEND | 3 | 0.836597 | 0.906777 | 0.193216 |
| Weibo | DAMMFND | 3 | 0.539440 | 1.608158 | 0.514075 |
| Weibo | RAMM-1.5B | 3 | 0.549798 | 1.614493 | 0.525008 |
| Weibo-21 | MDFEND | 3 | 0.818586 | 0.926648 | 0.207860 |
| Weibo-21 | DAMMFND | 3 | 0.614439 | 1.507049 | 0.448290 |
| Weibo-21 | RAMM-1.5B | 3 | 0.450510 | 1.730791 | 0.618682 |

## t-SNE Visualizations

<table align="center">
  <tr>
    <th align="center">RAMM-7B</th>
    <th align="center">RAMM-1.5B</th>
  </tr>
  <tr>
    <td align="center">
      <a href="./docs/ramm-7b-2d.pdf">
        <img src="./docs/ramm-7b-2d.png" width="320">
      </a>
      <br>
      <b>(a) 2D t-SNE</b>
    </td>
    <td align="center">
      <a href="./docs/ramm-1.5b-2d.pdf">
        <img src="./docs/ramm-1.5b-2d.png" width="320">
      </a>
      <br>
      <b>(b) 2D t-SNE</b>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="./docs/ramm-7b-3d.pdf">
        <img src="./docs/ramm-7b-3d.png" width="320">
      </a>
      <br>
      <b>(c) 3D t-SNE</b>
    </td>
    <td align="center">
      <a href="./docs/ramm-1.5b-3d.pdf">
        <img src="./docs/ramm-1.5b-3d.png" width="320">
      </a>
      <br>
      <b>(d) 3D t-SNE</b>
    </td>
  </tr>
</table>

<p align="center">
  <em>Click on each figure to view the high-resolution PDF.</em>
</p>
