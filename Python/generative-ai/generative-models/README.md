# Generative Models Lab

BTH DV2658 · Assignment 2510 · Abdalrahman Mohammed and Casper Aborres

Two experiments examine what common objectives miss in generative modeling. The LSTM beta-VAE
compares reconstruction and regularization for anomaly detection. The SeqGAN diagnostic study
tracks whether better likelihood comes with more repetitive outputs.

| Experiment | Notebook | Archived evidence |
| --- | --- | --- |
| LSTM beta-VAE for time-series anomaly detection | [LSTM beta-VAE](lstm-beta-vae.ipynb) | [Beta sweep and threshold counts](results/lstm-beta-vae.csv) |
| SeqGAN quality and diversity | [SeqGAN diagnostics](seqgan-diagnostics.ipynb) | [Round-by-round scores](results/seqgan-rounds.csv) · [Oracle, hyperparameter and temperature comparisons](results/seqgan-comparisons.csv) |

## LSTM beta-VAE

The encoder processes three-step windows from 13 sensor channels. The experiment sweeps beta
over 0.1, 1.0 and 5.0 and uses a chronological training, calibration and test split with gaps
between overlapping windows. It compares a calibration-set 90th percentile with an adaptive
threshold based on the previous 30 errors.

| Beta | Test reconstruction MSE | Unweighted KL | Static flags | Dynamic flags |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.016728 | 0.049542 | 0 | 0 |
| 1.0 | 0.024170 | 0.004897 | 3 | 1 |
| 5.0 | 0.044906 | 0.000021 | 18 | 5 |

In the submitted run, stronger KL weighting reduced the KL term and increased reconstruction
error. The adaptive threshold flagged fewer windows at beta 1 and 5. These are counts of
flagged windows. Labeled anomalies would be needed to compare detection accuracy.

![Original beta sweep showing reconstruction MSE rising while KL falls](results/lstm-beta-vae.png)

## SeqGAN quality and diversity

The 50-round baseline used generator learning rate 0.01 and 16 Monte Carlo rollouts. The
evaluation measured oracle negative log-likelihood (NLL), BLEU-2, Self-BLEU and Distinct-2
every five generator updates. Two controlled variants doubled the learning rate or halved
the rollouts. A separate experiment resampled the final checkpoint at two temperatures.

| Measure | Round 0 | Round 50 |
| --- | ---: | ---: |
| Oracle NLL | 9.0884 | 8.7126 |
| BLEU-2 | 0.0664 | 0.0846 |
| Self-BLEU | 0.0682 | 0.1281 |
| Distinct-2 | 0.8728 | 0.7495 |

Likelihood improved while bigram diversity fell. About 99.8% of final sequences were still
unique, which points to repetition of short patterns. Raising sampling temperature from
1.00 to 1.10 increased Distinct-2 from about 74.94% to 81.04% while worsening oracle NLL.
The coursework tested one seed per configuration.

![Archived SeqGAN diagnostic curves for the baseline and both hyperparameter variants](results/seqgan-rounds.png)

## Run the notebooks

Use Python 3.12 and start Jupyter from this project directory.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab
```

- **LSTM beta-VAE.** Run all cells for a seeded synthetic example. To use the original
  419-by-13 Lab 1 binary, place your authorized copy at `data_lab1/sample_data.dat` or
  set `BTH_VAE_DATA_FILE` to its path. The table and chart above record the original submission.
- **SeqGAN diagnostics.** Run all cells to review the archived metrics and score a small
  synthetic example. Set `SEQGAN_REFERENCE_FILE` and `SEQGAN_GENERATED_FILE` to score
  your own whitespace-delimited token sequences. For retraining or recomputing oracle
  NLL, use your original coursework notebook with the Lab 2 TensorFlow 1 model and
  oracle parameters (`target_params_py3.pkl`). Repeating the adversarial variants
  from the same starting point also requires the matching `pretrained.ckpt` and oracle sequences.

The assignment extends BTH DV2658 Lab 1 and Lab 2. See the repository's
[reuse and attribution notes](../../../docs/reuse-and-attribution.md) for course materials.
