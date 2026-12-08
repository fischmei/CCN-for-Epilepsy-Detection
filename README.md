# Pediatric Epileptic Seizure Detection from EEG Spectrograms

**Carolina Fischmeister · APS360 Applied Fundamentals of Deep Learning**

This project compares an artificial neural network (ANN) baseline with two convolutional neural networks (CNNs) that combine EEG derivations using learned attention (Model 1) or averaging (Model 11). Each model scores ten-second EEG windows from standardized log-power spectrograms with 23 derivations, 40 frequency bins, and 19 time frames.

[Final report (PDF)](outputs/final_report/APS360_Final_Report.pdf) · [LaTeX source](outputs/final_report/APS360_Final_Report.tex) · [Model 1 validation examples](outputs/final_report/figures/model_01_validation_examples.png)

## Results

The CHB-MIT splits contain 16 training, three validation, and four held-out test patients. Model 1 had the highest validation average precision (AP) in the ten-configuration sweep, at 0.4583. Its final threshold of 0.31192303 maximized balanced accuracy on the validation patients. The ANN and averaging CNN retained a threshold of 0.05. [CNN sweep](data/reports/cnn_hyperparameter_sweep/cnn_hyperparameter_sweep_comparison.csv) · [Validation threshold selection](outputs/best_model/20261206T205147968199Z/validation/selected_attention_checkpoint.csv) · [Matched-threshold validation comparison](outputs/best_model/20261206T205147968199Z/validation/ablation_at_0_05.csv)

| Held-out CHB-MIT model | Threshold | AP | Sensitivity | False-positive windows per non-seizure hour |
| --- | ---: | ---: | ---: | ---: |
| ANN | 0.05 | 0.1455 | 79.53% | 84.52 |
| Model 1, validation-selected threshold | 0.31192303 | 0.0781 | 74.27% | 55.46 |
| Model 1, matched threshold | 0.05 | 0.0781 | 87.13% | 104.42 |
| Model 11 | 0.05 | 0.0147 | 70.18% | 90.19 |

The ANN had the highest held-out AP. At its validation-selected threshold, Model 1 had the fewest false-positive windows per non-seizure hour. All three models had held-out precision below 1%. [Held-out metrics](outputs/best_model/20261206T205147968199Z/chbmit_test/metrics.csv) · [Window scores](outputs/best_model/20261206T205147968199Z/chbmit_test/window_probabilities.csv)

The external Siena evaluation included seven adult EEG recordings from four patients. With the CHB-MIT thresholds and an adapted montage, pooled AP was 0.0379 for attention and 0.0453 for averaging. The CHSZ work was a compatibility audit. Inference was skipped because the physical amplitude unit of the released signals could not be verified. [Siena results by patient and pooled](outputs/best_model/siena_external/expanded/20261206T220634665361Z/patient_and_pooled_comparison.csv) · [CHSZ file audit](outputs/best_model/chsz_exploratory/20261206T211057195689Z/file_audit.csv)

## Notebooks

| Experiment | Source | Saved execution |
| --- | --- | --- |
| ANN baseline | [ANN_Baseline.ipynb](notebooks/ANN_Baseline.ipynb) | [Validation](outputs/notebooks/progress_report/ANN_Baseline_executed.ipynb) |
| Attention sweep and averaging ablation | [CNN_Models.ipynb](notebooks/CNN_Models.ipynb) | [Sweep](outputs/notebooks/progress_report/CNN_Models_sweep_executed.ipynb) · [Model 11](outputs/notebooks/progress_report/CNN_Models_model_11_executed.ipynb) |
| Checkpoint selection and external evaluation | [Best_Model.ipynb](notebooks/Best_Model.ipynb) | [Held-out CHB-MIT](outputs/notebooks/Best_Model_executed.ipynb) · [Siena](outputs/notebooks/Best_Model_Siena_Expanded_executed.ipynb) · [CHSZ audit](outputs/notebooks/Best_Model_CHSZ_executed.ipynb) |

## Run locally

From the repository root, install the Python dependencies and register the notebook kernel.

```sh
python -m pip install facetpy==2.0.2 mne numpy scipy torch pandas matplotlib scikit-learn jupyterlab ipykernel
python -m ipykernel install --user --name aps360 --display-name "Python (APS360)"
```

Download the CHB-MIT EDFs, case summaries, and recording manifests into `data/raw/chbmit/`, preserving the published paths. Generate the cleaned files with the first command below. The repository already contains the 23-channel split manifests and training normalization used in the report. To regenerate the manifests, run the remaining commands in order. [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)

```sh
python scripts/clean_chbmit.py
python scripts/prepare_windows.py
python scripts/split_dataset.py
python scripts/select_channels.py
```

The source notebooks contain switches for training, running the sweep, and evaluating checkpoints. Exact inference reruns require the original `.pth` files at the paths recorded in the results CSVs. The repository includes saved notebook outputs, metrics, and prediction scores for review without those files. For external evaluation, use the Siena recordings and seizure lists for PN00, PN01, PN03, and PN05 under `data/external/Siena/`, or the CHSZ audit input `prepro_subject_7.mat` under `data/external/CHSZ/`. [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/1.0.0/) · [CHSZ dataset](https://doi.org/10.5281/zenodo.19333249)

Rebuild the PDF by running `tectonic APS360_Final_Report.tex` from `outputs/final_report/`.
