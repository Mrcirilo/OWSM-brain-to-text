# Thesis runs

The five notebooks that produced the results of the thesis, kept as they ran in Google Colab. The code, its comments and the outputs are unchanged, so they're in Spanish, like the thesis. The text cells were rewritten in English to explain each step. To train the final recipe yourself, use [`../owsm_brain_to_text.ipynb`](../owsm_brain_to_text.ipynb), the cleaned-up version.

| Notebook | What it does | Thesis | Results |
|---|---|---|---|
| [`owsm_decoder_seeg.ipynb`](owsm_decoder_seeg.ipynb) | random encoder, deep frontend ×2 and frozen OWSM decoder (run `decoder`, WER 0.209) | Table 6.1 | [`phase1_encoder/`](../../results/phase1_encoder/) |
| [`owsm_decoder_seeg_preentrenado.ipynb`](owsm_decoder_seeg_preentrenado.ipynb) | the same, with the encoder fine-tuned from OWSM's weights (WER 0.967) | Table 6.1 | [`phase1_encoder/`](../../results/phase1_encoder/) |
| [`owsm_frontends.ipynb`](owsm_frontends.ipynb) | six frontends trained for 40 epochs, and the cost of two more; deep ×4 became the final recipe (WER 0.206) | Table 6.2, Figures 6.1 and 6.2 | [`phase1_frontends/`](../../results/phase1_frontends/) |
| [`owsm_comparacion_decoders.ipynb`](owsm_comparacion_decoders.ipynb) | OWSM's decoder frozen, with LoRA, fine-tuned and trained from scratch (frozen: WER 0.199) | Table 6.3, Figure 6.3 | [`phase1_decoders/`](../../results/phase1_decoders/) |
| [`owsm_fase2.ipynb`](owsm_fase2.ipynb) | phase 2: models trained on the first *k* sessions, tested on seen and future sessions | Table 6.4, Figures 6.4 to 6.11 | [`phase2_chronological/`](../../results/phase2_chronological/) |

The paths in the code point to my Google Drive (`MyDrive/TFG/...`): to run one again, change `DRIVE_DATA` in section 2. Colab has changed since most of them ran, so if an install cell fails, use the one in the clean notebook (runtime version 2026.10).
