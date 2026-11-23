# Pediatric Epileptic Seizure Detection from EEG Spectrograms: Progress Report

**Carolina Fischmeister · APS360**

## 1. Brief Project Description

About one in ten people will have an epileptic seizure in their lifetime, and 33% of people who have a seizure go on to develop epilepsy. Epilepsy is one of the most common chronic neurological conditions in children. Electroencephalography (EEG) records the brain's electrical activity and is essential for diagnosing and managing epilepsy. Learning to recognize seizure patterns in EEG takes years, and visual examination and annotation are time-consuming. Short-time Fourier transform (STFT) spectrograms show the time-frequency patterns associated with seizures. [[1]](#ref-engel) [[2]](#ref-johnshopkins) [[3]](#ref-maganti) [[4]](#ref-kaur) [[5]](#ref-mandhouj)

**Research question:** How do different neural network architectures influence pediatric epileptic seizure detection in EEG spectrograms?

My objective is to maximize seizure sensitivity while minimizing false-positive detections. I compare an artificial neural network (ANN) baseline with a convolutional neural network (CNN) that uses channel-aware attention. Each model takes a standardized log-power STFT spectrogram of a ten-second EEG window as a `(23, 40, 19)` tensor and predicts seizure (1) or non-seizure (0). Future sweeps will examine learning rate, dropout, channel-aware attention, and class-imbalance handling.

```mermaid
flowchart TD
    A["CHB–MIT EEG and seizure annotations"] --> B["Split by patient · 70% training, 15% validation, 15% testing"]
    B --> C["Band-pass filter at 0.5–40 Hz and select 23 derivations"]
    C --> D["Create and label non-overlapping ten-second windows"]
    D --> E["Compute and standardize STFT · 23 × 40 × 19"]
    E --> F["Train and compare the ANN and CNN"]
    F --> G["Predict seizure if P(seizure) ≥ 0.05"]
    G --> H["Evaluate AP, sensitivity, precision, and false positives per hour"]
```

*Figure 1. General project flow.*

**Table 1. Evaluation metrics for seizure-window detection**

| Metric | Interpretation |
| --- | --- |
| Sensitivity | Proportion of seizure windows correctly detected. |
| Precision | Proportion of predicted seizure windows that contain seizures. |
| Average precision (AP) | Summarizes precision across recall levels and emphasizes retrieval of rare positive examples. [[5]](#ref-mandhouj) |
| False-positive windows per hour | Incorrectly flagged windows per non-seizure EEG hour. |
| F1 score | Harmonic mean of precision and sensitivity. |

Missed seizures can delay recognition and intervention. False-positive detections can increase the workload of EEG reviewers, lead to unnecessary investigations, and contribute to alarm fatigue. Sensitivity measures how often the model finds seizure windows. Precision and false positives per hour help assess whether automated detection can support clinical EEG monitoring. [[6]](#ref-saab) [[7]](#ref-ganguly)

![Standardized log-power spectrogram for the C3–P3 bipolar derivation over ten seconds](outputs/figures/progress_report/readme/validation-input.png)

*Figure 2. Example model input from the C3–P3 bipolar derivation.*

## 2. Data Processing

I downloaded the CHB-MIT Scalp EEG Database from PhysioNet. The pipeline processed 686 recording files from 24 case folders representing 23 patients. The `chb01` and `chb21` folders contain recordings from the same patient. The EEG recordings were sampled at 256 Hz and include annotated seizure intervals. I randomly assigned 16 patients to training, three to validation, and four to testing, targeting a 70% / 15% / 15% split. Each patient's recordings stay in one split to prevent leakage. Recording durations vary, so window counts differ from the nominal patient-split proportions. [[8]](#ref-physionet)

I band-pass filtered each EEG recording at 0.5–40 Hz using FACETpy to remove slow drift and higher-frequency activity, with a possible loss of high-frequency information. I retained 23 consistent bipolar derivations and excluded 31 recordings with incompatible channel layouts. A CSV manifest records the patient, recording, start and end of each non-overlapping ten-second window, and its ground-truth label. Any overlap with an annotated seizure makes the window positive. This rule introduces uncertainty near seizure boundaries when only a small portion of the window overlaps a seizure. [[9]](#ref-facetpy)

The pipeline converts each window on demand with a Hann-tapered STFT to reduce spectral leakage. It uses 256-sample analysis frames (one second) and a 128-sample overlap (half a second). The 1–40 Hz range yields 40 frequency bins and 19 time frames per derivation. I log-transform the power and standardize it using means and standard deviations estimated from 5,000 training windows. The CNN receives a `(23, 40, 19)` tensor, which the ANN flattens into 17,480 features. [[10]](#ref-harris)

### 2.1 Class Imbalance

**Table 2. Seizure and non-seizure windows in the processed dataset**

| Data split | Seizure | Non-seizure | Total | Non-seizure to seizure |
| --- | ---: | ---: | ---: | ---: |
| Training | 904 | 191,917 | 192,821 | 212.3:1 |
| Validation | 186 | 31,471 | 31,657 | 169.2:1 |
| Testing | 171 | 118,012 | 118,183 | 690.1:1 |

The training set has about 212 non-seizure windows for every seizure window. The ANN baseline uses class-weighted cross-entropy with weights `[1, 20]`. The primary CNN uses seeded weighted sampling with replacement (80% negative and 20% positive draws) and ordinary cross-entropy. Both reported runs used the original training windows. I will evaluate the implemented seizure-window time-shifting augmentation in a future run. The validation set retains its observed seizure prevalence of 0.59%.

### 2.2 Future Testing Data

I will use the held-out test patients after validation-driven tuning of epoch count, batch size, learning rate, dropout, class balance, the seizure classification threshold, and augmentation. I also plan to test on the CHSZ dataset from Huazhong University of Science and Technology, collected from 27 pediatric patients aged three months to ten years. [[11]](#ref-chsz)

## 3. Model Contributions

### 3.1 Baseline Model

The ANN flattens each `(23, 40, 19)` spectrogram into 17,480 features. It uses two fully connected hidden layers of 128 and 64 neurons with ReLU, followed by a two-neuron output layer. It has 2,245,954 trainable parameters. Flattening provides a straightforward baseline and discards the input's explicit time-frequency structure.

```mermaid
flowchart LR
    A["Spectrogram<br/>23 × 40 × 19"] --> B["Flatten<br/>17,480 values"]
    B --> C["Dense + ReLU<br/>128 neurons"]
    C --> D["Dense + ReLU<br/>64 neurons"]
    D --> E["Output<br/>2 logits"]
```

*Figure 3. Baseline ANN architecture.*

I trained for five epochs with Adam at a learning rate of 0.001, batch size 64, class weights `[1, 20]`, and no augmentation. Epoch four achieved the highest validation AP (0.4095) and was saved as the best checkpoint. At threshold 0.05, it detects 119 out of 186 seizure windows (63.98% sensitivity), with 2.58% precision and 51.44 false-positive windows per non-seizure hour. Falling training loss and rising validation loss around epoch four suggest possible overfitting. Section [3.3](#33-model-results-and-comparisons) shows examples of correct classifications and errors.

### 3.2 Primary Model

My four-convolution CNN treats each of the 23 bipolar spectrograms as a separate input to a shared encoder, followed by learned derivation attention. The encoder has two residual blocks with 3 × 3 convolutions, channel widths of 1 → 8 → 8 and 8 → 16 → 32, and identity or 1 × 1 projection shortcuts. Squeeze-and-excitation (SE) modules recalibrate the convolutional feature maps. Each block ends with 2 × 2 pooling, giving shapes of 8 × 20 × 9 and 32 × 10 × 4. [[12]](#ref-yan) [[13]](#ref-he) [[14]](#ref-hu)

Each derivation's final feature map is flattened to 1,280 values and projected to a 32-dimensional embedding. A softmax scorer learns attention weights to fuse the 23 embeddings, followed by dropout of 0.3 and a two-logit classifier. The shared encoder preserves each derivation's time-frequency features, and the attention layer learns which derivations contribute most strongly to a prediction. [[15]](#ref-thien)

```mermaid
flowchart TD
    A["Spectrogram · 23 × 40 × 19"] --> B["23 derivations · shared encoder"]
    B --> C["Residual + SE block 1 · 1 → 8 → 8 · pooled to 8 × 20 × 9"]
    C --> D["Residual + SE block 2 · 8 → 16 → 32 · pooled to 32 × 10 × 4"]
    D --> E["Flatten each derivation to 1,280 values"]
    E --> F["Project each derivation to 32 features"]
    F --> G["Fuse derivations with softmax attention"]
    G --> H["Dropout 0.3 and two output logits"]
```

*Figure 4. Primary CNN architecture.*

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

*Figure 5. Validation confusion matrices at threshold 0.05.*

| ANN baseline | Primary CNN |
| --- | --- |
| ![ANN spectrograms showing true positive, true negative, false positive, and false negative predictions](outputs/figures/progress_report/readme/ann-validation-examples.png) | ![CNN spectrograms showing true positive, true negative, false positive, and false negative predictions](outputs/figures/progress_report/readme/cnn-validation-examples.png) |

*Figure 6. Correctly and incorrectly classified validation spectrograms at threshold 0.05.*

The CNN improved average precision and detected 48 additional seizure windows. It also flagged 2,969 additional false-positive windows. The higher sensitivity comes with a substantial false-positive burden at this threshold.

The validation outputs are available in the executed [ANN baseline notebook](outputs/notebooks/progress_report/ANN_Baseline_executed.ipynb) and [primary CNN notebook](outputs/notebooks/progress_report/CNN_Models_executed.ipynb).

### 3.4 Conclusion

The primary CNN improved average precision and seizure sensitivity over the ANN. My next step is to train more CNN configurations through a focused sweep over learning rate, batch size, dropout, epoch count, class-imbalance handling, and augmentation. I will then evaluate confidence calibration and classification thresholds on the validation set before evaluating the held-out patients and the separate CHSZ dataset.

## References

1. <a id="ref-engel"></a> J. Engel, T. A. Pedley, and J. Aicardi, *Epilepsy: A Comprehensive Textbook*. Lippincott Williams & Wilkins, 2007. Accessed Oct. 18, 2026. [Google Books](https://books.google.com/books?id=x2XWZ5Pm8rQC)
2. <a id="ref-johnshopkins"></a> Johns Hopkins Medicine, “Seizures and Epilepsy in Children,” *Johns Hopkins Medicine Health Library*, 2019. Accessed Oct. 18, 2026. [Article](https://www.hopkinsmedicine.org/health/conditions-and-diseases/epilepsy/seizures-and-epilepsy-in-children)
3. <a id="ref-maganti"></a> R. K. Maganti and P. Rutecki, “EEG and Epilepsy Monitoring,” *Continuum*, vol. 19, no. 3, pp. 598–622, June 2013. [DOI](https://doi.org/10.1212/01.CON.0000431378.51935.d8)
4. <a id="ref-kaur"></a> T. Kaur et al., “Artificial Intelligence in Epilepsy,” *Neurology India*, vol. 69, no. 3, pp. 560–566, May 2021. [DOI](https://doi.org/10.4103/0028-3886.317233)
5. <a id="ref-mandhouj"></a> B. Mandhouj, M. A. Cherni, and M. Sayadi, “An Automated Classification of EEG Signals Based on Spectrogram and CNN for Epilepsy Diagnosis,” *Analog Integrated Circuits and Signal Processing*, vol. 108, no. 1, pp. 101–110, Feb. 2021. [DOI](https://doi.org/10.1007/s10470-021-01805-2)
6. <a id="ref-saab"></a> K. Saab, S. Tang, M. Taha, C. Lee-Messer, C. Ré, and D. L. Rubin, “Towards trustworthy seizure onset detection using workflow notes,” *npj Digital Medicine*, vol. 7, art. 42, 2024. [DOI](https://doi.org/10.1038/s41746-024-01008-9)
7. <a id="ref-ganguly"></a> T. M. Ganguly, C. A. Ellis, D. Tu, R. T. Shinohara, K. A. Davis, B. Litt, and J. Pathmanathan, “Seizure Detection in Continuous Inpatient EEG: A Comparison of Human vs Automated Review,” *Neurology*, vol. 98, no. 22, pp. e2224–e2232, 2022. [DOI](https://doi.org/10.1212/WNL.0000000000200267)
8. <a id="ref-physionet"></a> “CHB-MIT Scalp EEG Database v1.0.0,” PhysioNet. Accessed Oct. 18, 2026. [Dataset](https://physionet.org/content/chbmit/1.0.0/)
9. <a id="ref-facetpy"></a> “FACETpy,” GitHub, 2026. Accessed Oct. 18, 2026. [Repository](https://github.com/fischmei/FACETpy)
10. <a id="ref-harris"></a> F. J. Harris, “On the use of windows for harmonic analysis with the discrete Fourier transform,” *Proceedings of the IEEE*, vol. 66, no. 1, pp. 51–83, 1978. [DOI](https://doi.org/10.1109/PROC.1978.10837)
11. <a id="ref-chsz"></a> Z. Wang and D. Wu, “EEG-Based Epileptic Seizure Detection Dataset (CHSZ),” Zenodo, 2026. [DOI](https://doi.org/10.5281/zenodo.19333249)
12. <a id="ref-yan"></a> P. Z. Yan, F. Wang, N. Kwok, B. B. Allen, S. Keros, and Z. Grinspan, “Automated Spectrographic Seizure Detection Using Convolutional Neural Networks,” *Seizure*, vol. 71, pp. 124–131, Oct. 2019. [DOI](https://doi.org/10.1016/j.seizure.2019.07.009)
13. <a id="ref-he"></a> K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” *CVPR*, pp. 770–778, 2016. [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
14. <a id="ref-hu"></a> J. Hu, L. Shen, and G. Sun, “Squeeze-and-Excitation Networks,” *CVPR*, pp. 7132–7141, 2018. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html)
15. <a id="ref-thien"></a> V. Thien Nhan, Y. N. T. Thi, N. N. X. Phuong, and X.-T. Tran, “TinyCNNDeep: Lightweight Attention-Based CNN for EEG Classification of Eye States and Sleep Deprivation,” June 25, 2026. Accessed Oct. 18, 2026. [arXiv](https://arxiv.org/abs/2606.26506v1)

## Appendix

### A. Grammar

I used OpenAI's ChatGPT to review grammar, clarity, and wording in the proposal.

### B. Project diagrams

I used ChatGPT to outline the original TikZ diagrams and completed them with reference to the proposal, lectures, and research.

### C. GitHub

[Public project repository](https://github.com/fischmei/CCN-for-Epilepsy-Detection)
