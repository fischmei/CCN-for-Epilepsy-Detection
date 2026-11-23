# Pediatric Epileptic Seizure Detection from EEG Spectrograms: Progress Report

**Carolina Fischmeister · APS360**

## 1. Brief Project Description

About one in ten people will have an epileptic seizure in their lifetime, and 33% of people who have a seizure go on to develop epilepsy. Epilepsy is one of the most common chronic neurological conditions in children. Electroencephalography (EEG) records the brain's electrical activity and is essential for diagnosing and managing epilepsy. Learning to recognize seizure patterns in EEG takes years, and visual examination and annotation are time-consuming. Short-time Fourier transform (STFT) spectrograms show the time-frequency patterns associated with seizures.

**Research question:** How do different neural network architectures influence pediatric epileptic seizure detection in EEG spectrograms?

My objective is to maximize seizure sensitivity while minimizing false-positive detections. I compare an artificial neural network (ANN) baseline with a convolutional neural network (CNN) that uses channel-aware attention. Each model takes a standardized log-power STFT spectrogram of a ten-second EEG window as a `(23, 40, 19)` tensor and predicts seizure (1) or non-seizure (0). Future sweeps will examine learning rate, dropout, channel-aware attention, and class-imbalance handling.

**Table 1. Evaluation metrics for seizure-window detection**

| Metric | Interpretation |
| --- | --- |
| Sensitivity | Proportion of seizure windows correctly detected. |
| Precision | Proportion of predicted seizure windows that contain seizures. |
| Average precision (AP) | Summarizes precision across recall levels and emphasizes retrieval of rare positive examples. |
| False-positive windows per hour | Incorrectly flagged windows per non-seizure EEG hour. |
| F1 score | Harmonic mean of precision and sensitivity. |

Missed seizures can delay recognition and intervention. False-positive detections can increase the workload of EEG reviewers, lead to unnecessary investigations, and contribute to alarm fatigue. Sensitivity measures how often the model finds seizure windows. Precision and false positives per hour help assess whether automated detection can support clinical EEG monitoring.

![Standardized log-power spectrogram for the C3–P3 bipolar derivation over ten seconds](outputs/figures/progress_report/readme/validation-input.png)

*Figure 1. Example model input from the C3–P3 bipolar derivation.*

## 2. Data Processing

I downloaded the CHB-MIT Scalp EEG Database from PhysioNet. The pipeline processed 686 recording files from 24 case folders representing 23 patients. The `chb01` and `chb21` folders contain recordings from the same patient. The EEG recordings were sampled at 256 Hz and include annotated seizure intervals. I randomly assigned 16 patients to training, three to validation, and four to testing, targeting a 70% / 15% / 15% split. Each patient's recordings stay in one split to prevent leakage. Recording durations vary, so window counts differ from the nominal patient-split proportions.

I band-pass filtered each EEG recording at 0.5–40 Hz using FACETpy to remove slow drift and higher-frequency activity, with a possible loss of high-frequency information. I retained 23 consistent bipolar derivations and excluded 31 recordings with incompatible channel layouts. A CSV manifest records the patient, recording, start and end of each non-overlapping ten-second window, and its ground-truth label. Any overlap with an annotated seizure makes the window positive. This rule introduces uncertainty near seizure boundaries when only a small portion of the window overlaps a seizure.

The pipeline converts each window on demand with a Hann-tapered STFT to reduce spectral leakage. It uses 256-sample analysis frames (one second) and a 128-sample overlap (half a second). The 1–40 Hz range yields 40 frequency bins and 19 time frames per derivation. I log-transform the power and standardize it using means and standard deviations estimated from 5,000 training windows. The CNN receives a `(23, 40, 19)` tensor, which the ANN flattens into 17,480 features.

### 2.1 Class Imbalance

**Table 2. Seizure and non-seizure windows in the processed dataset**

| Data split | Seizure | Non-seizure | Total | Non-seizure to seizure |
| --- | ---: | ---: | ---: | ---: |
| Training | 904 | 191,917 | 192,821 | 212.3:1 |
| Validation | 186 | 31,471 | 31,657 | 169.2:1 |
| Testing | 171 | 118,012 | 118,183 | 690.1:1 |

The training set has about 212 non-seizure windows for every seizure window. The ANN baseline uses class-weighted cross-entropy with weights `[1, 20]`. The primary CNN uses seeded weighted sampling with replacement (80% negative and 20% positive draws) and ordinary cross-entropy. Both reported runs used the original training windows. I will evaluate the implemented seizure-window time-shifting augmentation in a future run. The validation set retains its observed seizure prevalence of 0.59%.

### 2.2 Future Testing Data

I will use the held-out test patients after validation-driven tuning of epoch count, batch size, learning rate, dropout, class balance, the seizure classification threshold, and augmentation. I also plan to test on the CHSZ dataset from Huazhong University of Science and Technology, collected from 27 pediatric patients aged three months to ten years.

## 3. Model Contributions

### 3.1 Baseline Model

The ANN flattens each `(23, 40, 19)` spectrogram into 17,480 features. It uses two fully connected hidden layers of 128 and 64 neurons with ReLU, followed by a two-neuron output layer. It has 2,245,954 trainable parameters. Flattening provides a straightforward baseline and discards the input's explicit time-frequency structure.

I trained for five epochs with Adam at a learning rate of 0.001, batch size 64, class weights `[1, 20]`, and no augmentation. Epoch four achieved the highest validation AP (0.4095) and was saved as the best checkpoint. At threshold 0.05, it detects 119 out of 186 seizure windows (63.98% sensitivity), with 2.58% precision and 51.44 false-positive windows per non-seizure hour. Falling training loss and rising validation loss around epoch four suggest possible overfitting. Section [3.3](#33-model-results-and-comparisons) shows examples of correct classifications and errors.

### 3.2 Primary Model

My four-convolution CNN treats each of the 23 bipolar spectrograms as a separate input to a shared encoder, followed by learned derivation attention. The encoder has two residual blocks with 3 × 3 convolutions, channel widths of 1 → 8 → 8 and 8 → 16 → 32, and identity or 1 × 1 projection shortcuts. Squeeze-and-excitation (SE) modules recalibrate the convolutional feature maps. Each block ends with 2 × 2 pooling, giving shapes of 8 × 20 × 9 and 32 × 10 × 4.

Each derivation's final feature map is flattened to 1,280 values and projected to a 32-dimensional embedding. A softmax scorer learns attention weights to fuse the 23 embeddings, followed by dropout of 0.3 and a two-logit classifier. The shared encoder preserves each derivation's time-frequency features, and the attention layer learns which derivations contribute most strongly to a prediction.

The CNN has 48,461 trainable parameters because it reuses convolutional filters across time-frequency locations and EEG derivations. I trained it for five epochs with Adam at a learning rate of 0.001, batch size 64, no augmentation, and 20% seizure-window sampling. Validation AP peaked in epoch one at 0.4583, while training loss continued to decrease. This pattern suggests possible overfitting or a training configuration that needs further tuning. The CNN took approximately overnight to train, so I completed one configuration for this report.

### 3.3 Model Results and Comparisons

I evaluated both saved checkpoints on the same 31,657 validation EEG windows. A model predicts a seizure when its softmax seizure-class score is at least 0.05.

**Table 3. Validation performance at threshold 0.05**

| Metric | Ideal | ANN baseline | Primary CNN |
| --- | :---: | ---: | ---: |
| Best epoch | | 4 | 1 |
| Average precision (AP) | ↑ | 0.4095 | **0.4583** |
| Sensitivity | ↑ | 63.98% | **89.78%** |
| Precision | ↑ | **2.58%** | 2.19% |
| Specificity | ↑ | **85.71%** | 76.28% |
| F1 score | ↑ | **0.0496** | 0.0427 |
| Balanced accuracy | ↑ | 0.7484 | **0.8303** |
| False-positive windows per non-seizure hour | ↓ | **51.44** | 85.40 |

| ANN baseline | Primary CNN |
| --- | --- |
| ![ANN validation confusion matrix. TN 26,974, FP 4,497, FN 67, TP 119.](outputs/figures/progress_report/readme/ann-confusion-matrix.png) | ![CNN validation confusion matrix. TN 24,005, FP 7,466, FN 19, TP 167.](outputs/figures/progress_report/readme/cnn-confusion-matrix.png) |

*Figure 2. Validation confusion matrices at threshold 0.05.*

| ANN baseline | Primary CNN |
| --- | --- |
| ![ANN spectrograms showing true positive, true negative, false positive, and false negative predictions](outputs/figures/progress_report/readme/ann-validation-examples.png) | ![CNN spectrograms showing true positive, true negative, false positive, and false negative predictions](outputs/figures/progress_report/readme/cnn-validation-examples.png) |

*Figure 3. Correctly and incorrectly classified validation spectrograms at threshold 0.05.*

The CNN improved average precision and detected 48 additional seizure windows. It also flagged 2,969 additional false-positive windows. The higher sensitivity comes with a substantial false-positive burden at this threshold.

The validation outputs are available in the executed [ANN baseline notebook](outputs/notebooks/progress_report/ANN_Baseline_executed.ipynb) and [primary CNN notebook](outputs/notebooks/progress_report/CNN_Models_executed.ipynb).

### 3.4 Conclusion

The primary CNN improved average precision and seizure sensitivity over the ANN. My next step is to train more CNN configurations through a focused sweep over learning rate, batch size, dropout, epoch count, class-imbalance handling, and augmentation. I will then evaluate confidence calibration and classification thresholds on the validation set before evaluating the held-out patients and the separate CHSZ dataset.
