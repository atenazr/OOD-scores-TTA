# Can OOD Scores Predict When Test-Time Adaptation Helps?
### A case study on thyroid nodule segmentation (TinyUSFM, TN3K → DDTI)

In my [previous study](https://github.com/atenazr/tta-ultrasound-study), I tested several test-time adaptation (TTA)
methods on an ultrasound foundation model. On average, they changed the Dice very little. But every method helped
some images and hurt others, so the gains and losses cancelled out.

So here I ask: **can we know, before adapting, which images TTA will help?** I use **OOD scores**, numbers that say
how different an image looks from the training data, and check if they are related to the Dice gain of each image.

**In short:** an OOD score from the first encoder block (MaRS) was moderately related to the gain of three TTA methods.
They helped more on the images that looked most different from the training data. This comes from one model and
one pair of datasets, so it is a first observation.

## Setup
| | |
|---|---|
| Model | [TinyUSFM](https://github.com/MacDunno/TinyUSFM), fine-tuned on TN3K in my previous study (not trained again) |
| Training data | TN3K, thyroid nodule ultrasound |
| New data | DDTI, thyroid nodule ultrasound from another source, 466 images (masks used only to compute the Dice) |
| TTA methods | the best version of each method from my previous study: BN-Adapt v2, TENT + source-prior, Mean-Teacher v1, ActMAD (location) |

## Approach
1. **Dice of every image.** I run each TTA method on DDTI and save the Dice of every image.
   The gain of an image = Dice with TTA − Dice without adaptation.
2. **OOD scores.** I take the features of the model (before adaptation) from block 0 (the first block) and
   block 11 (the last block), one vector per image. Then I compute three scores (higher = more different from TN3K):
   - **MaRS** (Di Salvo, Doerrich & Ledig, MICCAI 2026): a small autoencoder learns to rebuild the TN3K features.
     If its error on an image is unusual compared with its errors on TN3K, the score is high.
   - **kNN**: the average distance to the 50 most similar TN3K images.
   - **Entropy**: how unsure the model's prediction is. This is the signal TENT uses.

   I look at the scores first for the whole dataset (average of TN3K test vs. DDTI), then for every image.
3. **Scores vs. gains.** I use the Spearman correlation between the score and the gain of each image:
   +1 = TTA helps the "different" images more, −1 = it hurts them more, 0 = no relation.
   Because I test 20 pairs, I use a strict p-value limit of 0.0025.

## Results

**TTA on DDTI** (without adaptation: Dice 0.611). "Better / worse" = Dice changed by more than 0.02.

| Method | Dice | Gain | Better / worse images |
|---|---|---|---|
| BN-Adapt v2 | 0.613 | +0.002 | 44 / 18 |
| TENT + source-prior | 0.616 | +0.005 | 59 / 19 |
| Mean-Teacher v1 | 0.616 | +0.005 | 138 / 123 |
| ActMAD (location) | 0.579 | −0.032 | 134 / 225 |

**How different does DDTI look?** Average score of each dataset:

| Score | TN3K test | DDTI | DDTI / TN3K |
|---|---|---|---|
| MaRS (block 0) | 392 | 1702 | 4.3× |
| kNN (block 0) | 0.034 | 0.057 | 1.7× |
| MaRS (block 11) | 320 | 804 | 2.5× |
| kNN (block 11) | 0.024 | 0.038 | 1.6× |
| Entropy | 0.043 | 0.047 | 1.1× |

The difference is largest with MaRS on block 0. The entropy is almost the same, so the model is about as sure
on DDTI as on TN3K.

![Score histograms](results/figures/fig_8_3_score_histograms.png)

**Scores vs. gains.** Spearman correlation (**bold** = below the strict p-value limit):

| Method | MaRS (block 0) | kNN (block 0) | MaRS (block 11) | kNN (block 11) | Entropy |
|---|---|---|---|---|---|
| BN-Adapt v2 | **+0.28** | +0.10 | −0.09 | −0.05 | −0.02 |
| TENT + source-prior | **+0.25** | +0.14 | −0.04 | +0.02 | +0.08 |
| Mean-Teacher v1 | −0.12 | −0.09 | −0.04 | +0.03 | +0.04 |
| ActMAD (location) | **+0.25** | +0.11 | −0.07 | −0.05 | −0.07 |

Mean gain in three groups of DDTI images, sorted by their MaRS (block 0) score
(low = most like TN3K, high = most different):

| Method | Low | Middle | High |
|---|---|---|---|
| BN-Adapt v2 | −0.003 | +0.002 | +0.006 |
| TENT + source-prior | 0.000 | +0.004 | +0.010 |
| Mean-Teacher v1 | +0.017 | +0.002 | −0.005 |
| ActMAD (location) | −0.080 | −0.033 | +0.018 |

![Scores vs. Dice gains](results/figures/fig_9_scatter_scores_vs_gains.png)
![Most TN3K-like and most different DDTI images (MaRS, block 0)](results/figures/fig_8_4_images_MaRS_block0.png)

**Quick checks** (done on the saved CSV files, not in the notebook):
- The score is not related to the order of the images in the test stream (ρ = −0.02).
- Without the 47 images the model almost completely missed (Dice below 0.1), the results are about the same.
- Resampling the images 1,000 times, ρ stays between about 0.17 and 0.35 for the three methods.

## Possible findings
1. The difference between TN3K and DDTI seems to be mostly in how the images look: it is clearest in the first block,
   and the model's confidence hardly changes.
2. BN-Adapt, TENT and ActMAD change the normalization layers, which can fix differences in appearance.
   Maybe this is why they helped more on the most different images, and less (or even hurt) on the TN3K-like ones.
3. Mean-Teacher showed the opposite trend, but it was weak. The entropy showed no clear relation.

## Limitations
- One model, one training and one test dataset, and one run.
- The correlations are moderate (about 0.25), so the score explains only a part of the gain.
- The images that look most different also have a lower Dice without adaptation, so part of the effect may come
  from having more room to improve.

## How to run
Open `part1-ood-tta-simple.ipynb` on Kaggle (GPU T4, Internet ON), add TN3K and DDTI as inputs, check the paths in
Section 2 and run all cells. The notebook downloads my fine-tuned model from the previous study, so nothing is trained
again. It saves the Dice, gains and scores of every image as CSV files, and all figures as PNG and PDF.
The datasets are not included here; please download them from their original sources.

## References
- F. Di Salvo, S. Doerrich, C. Ledig, *MaRS: Robust Out-of-Distribution Detection via Mahalanobis Residual Scoring*, MICCAI 2026, arXiv:2606.22649.
- Y. Sun, Y. Ming, X. Zhu, Y. Li, *Out-of-Distribution Detection with Deep Nearest Neighbors*, ICML 2022.
- C. Ma et al., *TinyUSFM: Towards Compact and Efficient Ultrasound Foundation Models*, arXiv:2510.19239, 2025.
- H. Gong et al., *Thyroid region prior guided attention for ultrasound segmentation of thyroid nodules*, Computers in Biology and Medicine, 2023 (TN3K).
- L. Pedraza et al., *An open access thyroid ultrasound image database*, Proc. SPIE 9287, 2015 (DDTI).

The TTA methods are described (with references) in my [previous study](https://github.com/atenazr/tta-ultrasound-study).
