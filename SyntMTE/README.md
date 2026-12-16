# SyntMTE baseline

Training code, data and weights for the SyntMTE baseline in the CalSin-LLM paper.

The code in `src/` is from https://github.com/Thorben010/SyntMTE (commit `fb9cd5c`,
MIT licence; Prein et al., ACS Appl. Mater. Interfaces 2025) with these changes:

- `src/main_seeded.py`: copy of `main.py` that takes `--seed` and does not require optuna
- `src/trainer.py`: optional `SYNTMTE_LOGTAG` suffix on the log directory, so parallel runs do not collide
- `src/models/composition_mlp.py`, `src/wrap_mtencoder.py`: compatibility fixes for newer scikit-bio and PyTorch

None of these change the training procedure.

## Checkpoints

| Path | Training | Used in |
|---|---|---|
| `checkpoints/nosynth/` | Kononova year split only | Tables 1, 5 |
| `checkpoints/synth_paper/` | synthetic recipes, then Kononova year split | Tables 2, 3 (run 1 of 4) |
| `checkpoints/synth_seed{0,1,2}/` | same, seeds 0, 1, 2 | Tables 2, 3 (runs 2–4) |

Their predictions are in `../predictions/syntmte/` under the same names.

## Data

| Path | Contents |
|---|---|
| `data/conditions/synth/` | LM-generated recipes (stage 1) |
| `data/conditions/year_split/` | Kononova year split: train up to 2014, test 2017–2020 |
| `data/conditions/year_split/test_ours918.csv` | the 918 test reactions used in the paper (subset of the 936 in `test.csv`) |
| `data/conditions/icsd2025/test.csv` | 2025 ICSD test set (181 reactions) |

## Running

```bash
pip install -r requirements.txt
git clone https://huggingface.co/thor1/MTEncoder_alexandria model_weights   # MTEncoder backbone

# two-stage training and prediction on both test sets, one seed
CUDA_VISIBLE_DEVICES=0 bash train.sh 0

# without synthetic data
python src/main_seeded.py --mode train --embedder_type MTEncoder --aggregation_mode mean \
    --dataset data/conditions/year_split --checkpoint_path '' \
    --predict_dataset data/conditions/year_split/test_ours918.csv

# prediction with a provided checkpoint
python src/main_seeded.py --mode predict --embedder_type MTEncoder --aggregation_mode mean \
    --dataset data/conditions/year_split \
    --predict_dataset data/conditions/year_split/test_ours918.csv \
    --checkpoint_path checkpoints/synth_paper/best_model.pth
```

Outputs go to `logs/<timestamp>/` (`best_model.pth`, `predict_dataset_with_preds.csv`).
Hyperparameters are the repository defaults: learning rate 4.39e-5, up to 200
epochs, early stopping with patience 5.

## Comparison with the original paper

Kononova year split, MAE in °C:

| | Sintering | Calcination |
|---|---|---|
| Prein et al. (journal version), synthetic + literature | 135.0 | 153.7 |
| This reproduction, synthetic + literature (4 runs) | 132.8 | 152.8 |
| Prein et al. (journal version), literature only | 141.0 | 160.0 |
| This reproduction, literature only (1 run) | 144.1 | 157.8 |

The reproduction is evaluated on 918 of the 936 test reactions.
