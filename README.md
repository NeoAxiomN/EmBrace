# [ICML 2026] EmBrace: A Collective Knowledge Fusion Framework Toward Unified EEG Foundation Models

<p align="center">
  <a href="https://github.com/NeoAxiomN/EmBrace">
    <img src="https://img.shields.io/badge/Github-Code-0A66C2?logo=github&logoColor=white" alt="Code">
  </a>
  &nbsp;
  <a href="https://openreview.net/forum?id=BJ5rYj8O8W">
    <img src="https://img.shields.io/badge/OpenReview-Paper-8A1538" alt="OpenReview">
  </a>
</p>

![EmBrace overview](./assets/intro.jpg)

![EmBrace knowledge fusion framework](./assets/method.jpg)


## 🔧 Setup

Install dependencies from the repository root:

```bash
uv sync
```

Verify the CLI entrypoints:

```bash
uv run python -m methods.embrace.main --help
uv run python -m methods.finetune.main --help
```

## 📂 Datasets and Checkpoints

Raw datasets, preprocessed EEG data, and pretrained checkpoints are not included in this repository. Please follow CBraMod ([GitHub](https://github.com/wjq-learning/CBraMod)) for EEG data preprocessing.

### Environment Variables

- `DATA_<DATASET>`: path to the preprocessed dataset directory (uppercase dataset name with `-` replaced by `_`, e.g., `DATA_BCICIV2A`).
- `WEIGHTS_CBRAMOD`, `WEIGHTS_LABRAM`, `WEIGHTS_CODEBRAIN`: paths to pretrained model checkpoints.
- Set `EMBRACE_META_<DATASET>` to specify a custom meta-feature directory.
- `RUNS_DIR`: output directory for logs and checkpoints (default: `runs/`).

### Meta-Feature Preprocessing

Dynamic fusion requires a `[channels, 10]` meta-feature array for each EEG sample. For example, to extract meta features for BCIC-IV-2a:

```bash
uv run python -m methods.embrace.preprocess \
  --data-path "$DATA_BCICIV2A" \
  --format lmdb \
  --zcr-version v2
```


## 🚀 Quick Start

### From Scratch

```bash
uv run python -m methods.finetune.main --config-name from_scratch/cbramod/bciciv2a
uv run python -m methods.finetune.main --config-name from_scratch/labram/bciciv2a
uv run python -m methods.finetune.main --config-name from_scratch/csbrain/bciciv2a
uv run python -m methods.finetune.main --config-name from_scratch/codebrain/bciciv2a
```

### Fine-tuning

```bash
uv run python -m methods.finetune.main --config-name finetune/cbramod/bciciv2a
uv run python -m methods.finetune.main --config-name finetune/labram/bciciv2a
uv run python -m methods.finetune.main --config-name finetune/csbrain/bciciv2a
uv run python -m methods.finetune.main --config-name finetune/codebrain/bciciv2a
```

### Knowledge Fusion

Fusion configs follow `config/embrace/fusion/<dataset>/t-<target>_s-<sources>.yaml`. Modify `model.sources` to change the source backbones.

Run knowledge fusion:

```bash
uv run python -m methods.embrace.main \
  --config-dir config/embrace/fusion/bciciv2a \
  --config-name t-cbramod_s-labram-cbramod-codebrain
```


Score candidate backbones with PARC:

```bash
uv run python -m methods.embrace.select \
  --config-dir config/embrace/select \
  --config-name bciciv2a
```

## 🗂 Output Layout

Training outputs are saved under `RUNS_DIR` with the following structure:

```text
runs/<YYYYMMDD>/<plan-name>-<timestamp>-<id>/
├── config.yaml
├── plan.yaml
├── manifest.yaml
├── logs/run.log
├── summary.json
└── seed-<N>/
    ├── checkpoints/best.pt
    ├── results.json
    └── confusion_matrix.{json,txt}
```

## 🔗 Citation

If you're using this repository in your research or applications, please cite using the following BibTeX:

```bibtex
@inproceedings{
  jia2026embrace,
  title={EmBrace: A Collective Knowledge Fusion Framework Toward Unified {EEG} Foundation Models},
  author={Ziyu Jia and Junyi Lin and Pu Wan and Jinxin Pi and Jingying Ma and Peiliang Gong and Xinliang Zhou and Yi Ding and Chenyu Liu},
  booktitle={Forty-third International Conference on Machine Learning},
  year={2026},
  url={https://openreview.net/forum?id=BJ5rYj8O8W}
}
```

## 🌹 Acknowledgments 👍

We sincerely appreciate the previous works, including BIOT ([GitHub](https://github.com/ycq091044/BIOT)), LaBraM ([GitHub](https://github.com/935963004/LaBraM)), CodeBrain ([GitHub](https://github.com/jingyingma01/CodeBrain)), CBraMod ([GitHub](https://github.com/wjq-learning/CBraMod)), and CSBrain ([GitHub](https://github.com/yuchen2199/CSBrain)) for their open-source implementations.
