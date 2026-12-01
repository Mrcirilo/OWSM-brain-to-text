# OWSM brain-to-text

Decoding attempted speech from intracortical neural activity with OWSM, an open Whisper-style speech recognition model.

This is my bachelor's thesis in Data Science at the Universitat Politècnica de València (2026). OWSM v3.1 gets a new input layer for neural features and is trained on the [Brain-to-Text '25](https://www.kaggle.com/competitions/brain-to-text-25) data to turn neural activity into text.

**Main result: 20.6% word error rate (WER) on the Brain-to-Text '25 validation set, with no external language model, after about 3 hours of training on one NVIDIA L4 GPU.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mrcirilo/OWSM-brain-to-text/blob/main/notebooks/owsm_brain_to_text.ipynb)

- **Thesis** (in Spanish): [`memoria/main.pdf`](memoria/main.pdf)
- **Notebook**: [`notebooks/owsm_brain_to_text.ipynb`](notebooks/owsm_brain_to_text.ipynb)
- **Thesis runs**, the notebooks that produced the results, with their outputs: [`notebooks/thesis_runs/`](notebooks/thesis_runs/)
- **Results** (CSV): [`results/`](results/)

## What this is about

Speech brain–computer interfaces (BCIs) record the motor cortex while a person tries to speak and turn that activity into text. Some recent systems reuse speech models pretrained on audio, such as Whisper. It's still unclear which parts of what these models learn from audio carry over to neural signals, how they cope with new recording days, and whether they can be adapted with modest resources.

This project looks at that with [OWSM](https://huggingface.co/espnet/owsm_v3.1_ebf_base) (Peng et al., 2024), an open encoder–decoder speech recognition model built with ESPnet:

1. **Encoder:** is OWSM's pretrained encoder useful for neural signals?
2. **Frontend:** what input layer do the neural features need, in error and in cost?
3. **Decoder:** does OWSM's pretrained decoder, and what it knows about language, transfer?
4. **New days:** how does the model do on recording days it has never seen?

It's a feasibility study on a single GPU, not an attempt to top the leaderboard.

## Data

Brain-to-Text '25 (Card et al., 2024): recordings from participant T15, with four microelectrode arrays (256 electrodes) in the speech motor cortex. Every 20 ms there are 512 features (threshold crossings and spike band power for each electrode), already z-scored per block.

- 45 sessions, from August 2023 to April 2025.
- About 8,000 training sentences and 1,426 validation sentences (41 sessions have validation data).
- The official test set has no public transcripts, so **the validation set is used as the test set**.

The data is not in this repo. You can download it from [Dryad](https://doi.org/10.5061/dryad.dncjsxm85).

## Final recipe

```
512 neural features every 20 ms
  → deep convolutional frontend ×4      (one vector every 80 ms)
  → E-Branchformer encoder              (OWSM v3.1 base architecture, random weights)
  → OWSM v3.1 decoder, frozen + CTC head
  → text
```

| Part | Choice |
|---|---|
| Frontend | Deep convolutional ×4, my own design. It replaces OWSM's audio frontend and subsampling: linear 512→512 + LayerNorm + GELU, then two stages, each with a Conv1d (kernel 5, stride 2) and two residual Conv1d blocks (kernel 5, LayerNorm, GELU, dropout 0.1), then linear → 384 + OWSM's positional encoding. |
| Encoder | OWSM v3.1 base architecture (E-Branchformer, 6 layers, d = 384), trained from scratch. |
| Decoder | OWSM v3.1 base, pretrained and frozen. Each sentence is fed as `<eng> <asr> <notimestamps>` + text, like an English transcription. |
| CTC head | Same vocabulary as the decoder, initialised from OWSM and trained. |
| Loss | 0.3 × CTC + 0.7 × attention, plus InterCTC on encoder layer 2 (weight 0.3). |
| Optimisation | AdamW. Learning rate 1e-3 for the frontend and the CTC head, and 5e-5 for the encoder (with one rate for everything, training diverged). WarmupLR with 1,500 steps, batches of 8 × 4 = 32 sentences, weight decay 0.01, gradient clipping at 100. White noise (0.5) on the training signal. |
| Training | 40 epochs, about 3 h on an L4. The epoch with the best validation accuracy is kept. |
| Decoding | Beam search with beam 5 and CTC weight 0.3, with end-of-sentence detection (`maxlenratio` 0) and no external language model. |
| Metric | Corpus WER on normalised text: lowercase, punctuation removed except apostrophes and hyphens. |

## Results

Unless said otherwise, the numbers are corpus WER with beam search on the whole validation set. Each configuration was trained once, with one seed. For a WER of about 0.21, the 95% bootstrap confidence interval over sentences is about ±0.012, so differences of one or two hundredths can be noise.

### Phase 1: finding the best model

Each experiment changes one thing with respect to the recipe.

**Encoder** (deep frontend ×2, frozen decoder)

| Encoder | WER (beam) | CER (beam) | WER (CTC greedy) |
|---|---|---|---|
| OWSM weights, frozen | 0.971 | 0.852 | 0.987 |
| OWSM weights + LoRA | 0.971 | 0.814 | 0.989 |
| OWSM weights, fine-tuned | 0.967 | 0.780 | 0.972 |
| **Random weights** | **0.209** | **0.161** | **0.273** |

With OWSM's weights the encoder never learns to read the signal. The same architecture trained from scratch learns without trouble.

**Frontend** (random encoder, frozen decoder, 40 epochs)

| Frontend | WER (beam) | Validation accuracy | Frontend parameters (M) | GFLOPs per second of signal (frontend + encoder) | Training hours (L4) |
|---|---|---|---|---|---|
| Patching ×4 (B2T'25 baseline) | 0.329 | 0.810 | 2.75 | 0.72 | 2.9 |
| Patching ×2 | 0.305 | 0.824 | 2.75 | 1.49 | 5.2 |
| Conv1d ×2 (Whisper-style) | 0.254 | 0.849 | 1.03 | 1.43 | 5.2 |
| Linear ×2 | 0.243 | 0.853 | 0.39 | 1.37 | 5.1 |
| Deep ×2 | 0.224 | 0.864 | 4.40 | 1.58 | 5.2 |
| **Deep ×4** | **0.206** | **0.877** | 8.33 | 0.98 | 3.0 |

The two deep frontends are the best. Deep ×4 has the lowest error and is also the cheapest of the ones that work well: the encoder gets half as many vectors, so it trains 42% faster than deep ×2 and needs less than half the GPU memory (7.9 GB peak instead of 17.0 GB).

**Decoder** (random encoder, deep frontend ×4, 60 epochs)

| Decoder | Validation accuracy | WER (beam) | CER (beam) | WER (CTC greedy) |
|---|---|---|---|---|
| **OWSM weights, frozen** | **0.873** | **0.199** | **0.154** | **0.270** |
| OWSM weights + LoRA (rank 8) | 0.863 | 0.222 | 0.170 | 0.281 |
| OWSM weights, fine-tuned | 0.871 | 0.212 | 0.170 | 0.286 |
| Trained from scratch | 0.802 | 0.275 | 0.235 | 0.305 |

OWSM's decoder does transfer. It brings the language it learned from 180,000 hours of transcriptions and works as an internal language model: kept frozen, it takes the WER from 0.270 (CTC alone) to 0.199. Fine-tuning it, with LoRA or fully, makes it slightly worse, and a decoder trained from scratch on 8,000 sentences is clearly worse. This comparison was run at the end of the project, with 60 epochs and a different optimisation (encoder learning rate 2e-4, 3,000 warmup steps, gradient clipping at 10), so its numbers are not directly comparable with the frontend table.

Phase 1 leaves the final recipe: random encoder, deep frontend ×4 and frozen OWSM decoder.

### Phase 2: new days

In phase 1 the model is trained and tested on sentences from the same days. A real BCI is used on days that haven't been recorded yet. To simulate this, a model is trained from scratch on the first *k* sessions in date order (*k* = 5, 10, …, 40) and tested on the whole validation set, split into sessions it has seen and future sessions. Here the epoch is chosen on a reserve of 1 in 10 training sentences per session (early stopping with patience 6), so the validation set is only used for testing.

| *k* | WER, seen sessions | WER, future sessions | Model trained on all sessions, same future sentences | WER, sessions 41–45 |
|---|---|---|---|---|
| 5 | 0.449 | 0.955 | 0.212 | 1.028 |
| 10 | 0.266 | 0.783 | 0.218 | 0.987 |
| 15 | 0.254 | 0.803 | 0.201 | 1.007 |
| 20 | 0.261 | 0.813 | 0.197 | 0.975 |
| 25 | 0.226 | 0.811 | 0.220 | 0.961 |
| 30 | 0.222 | 0.777 | 0.227 | 0.956 |
| 35 | 0.202 | 0.790 | 0.245 | 0.908 |
| 40 | 0.214 | 0.657 | 0.255 | 0.657 |

- On days it has seen, the model works: 0.20–0.27 from *k* = 10 on, and 0.20–0.21 with 35 or 40 sessions, the same as the model trained on all sessions.
- On new days it fails: around 0.80 from *k* = 10 to 35, and more old sessions barely help. A model that did see those days gets 0.20–0.26 on the same sentences, so the sentences aren't harder. The day is new.
- The drop at *k* = 40 most likely comes from sessions 40 to 45 being close in time (session 40 was recorded two days before session 41), not from 40 sessions being a threshold.

Chapter 6 of the thesis goes further: which words the model gets right, how similar its mistakes sound to the right word, and what the decoder adds.

### In short

- OWSM's architecture and decoder are worth reusing. Its encoder weights, with this recipe, are not.
- The frontend changes the WER by up to 0.12 and sets most of the cost. Deep ×4 is the best trade-off.
- The main obstacle for daily use is that the signal changes from one day to the next. Fixing it needs data from the new day, to recalibrate the model or to adapt it while it's in use.

For reference, end-to-end systems without a language model get between 10% and 16% WER on Brain-to-Text '25 (Section 6.3 of the thesis). They use things this project doesn't: per-day input layers, stronger data augmentation, much longer training and larger or fine-tuned decoders.

## Reproducing

[`notebooks/owsm_brain_to_text.ipynb`](notebooks/owsm_brain_to_text.ipynb) trains and evaluates the final recipe. Its first cell holds the whole recipe, and changing a few settings reproduces the frontend and encoder comparisons and phase 2.

1. Download the Brain-to-Text '25 data from [Dryad](https://doi.org/10.5061/dryad.dncjsxm85) and put the `hdf5_data_final` folder (one subfolder per session) in your Google Drive.
2. Open the notebook in Google Colab with an L4 GPU, high RAM and runtime version 2026.10.
3. Set `DATA_DIR` in the first cell. A first run with `TEST_RUN = True` checks the whole pipeline in 20–30 minutes.
4. Run all the cells. The first time, the install cell installs ESPnet and restarts the session: then run all the cells again.

The final recipe trains in about 3 hours on an L4 and evaluates in about 20 minutes. A backup goes to Drive every 5 epochs, so if Colab disconnects you run the notebook again and it carries on from there.

The decoder comparison used a different optimisation and is not in this notebook. It and every other result in the thesis come from the notebooks in [`notebooks/thesis_runs/`](notebooks/thesis_runs/), kept as they ran: the code and the outputs are untouched (in Spanish), and the text cells explain each step in English.

**Environment.** Everything ran with `espnet==202511` (later versions removed ESPnet-EZ) on the October 2026 Colab runtime (Python 3.13, PyTorch 2.11, NumPy 2.1.3). On newer runtimes ESPnet 202511 doesn't install cleanly, so the notebook asks for runtime version 2026.10.

## Repository structure

```
.
├── notebooks/
│   ├── owsm_brain_to_text.ipynb   training and evaluation; the recipe is the first cell
│   └── thesis_runs/               the notebooks that produced the thesis results, with their outputs
├── results/                       CSV files behind the tables and figures of the thesis
├── memoria/                       thesis: LaTeX source and PDF (in Spanish)
└── archive/                       development stage, kept for traceability
    ├── results/                   earlier runs, including the CTC-only models (no attention decoder)
    └── notebooks/, main_src/      earlier notebooks and code
```

## Citation

```bibtex
@thesis{tzenkov2026owsm,
  author      = {Tzenkov, Kiril Ivaylov},
  title       = {Adaptación del modelo {OWSM} para la decodificación de actividad neuronal intracortical en el reto {Brain-to-Text '25}},
  type        = {Bachelor's thesis},
  institution = {Universitat Politècnica de València},
  year        = {2026}
}
```

## Acknowledgements

Supervised by David Gimeno Gómez and Salvador España Boquera (DSIC, Universitat Politècnica de València).

This work builds on [ESPnet](https://github.com/espnet/espnet), ESPnet-EZ ([Someki et al., 2024](https://arxiv.org/abs/2409.09506)) and the [OWSM v3.1 base](https://huggingface.co/espnet/owsm_v3.1_ebf_base) model. The first version of the training notebook started from Masao Someki's ESPnet-EZ example for fine-tuning OWSM.

## References

- Card, N. S., et al. (2024). An accurate and rapidly calibrating speech neuroprosthesis. *New England Journal of Medicine*, 391(7), 609–618. https://doi.org/10.1056/NEJMoa2314132
- Peng, Y., et al. (2024). OWSM v3.1: Better and faster open Whisper-style speech models based on E-Branchformer. *Interspeech 2024*. https://doi.org/10.21437/Interspeech.2024-1194
- Someki, M., et al. (2024). ESPnet-EZ: Python-only ESPnet for easy fine-tuning and integration. *IEEE SLT 2024*. https://arxiv.org/abs/2409.09506
