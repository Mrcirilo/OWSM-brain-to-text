# Results

The CSV files behind the tables and figures of the thesis, one folder per experiment, as the notebooks in [`notebooks/thesis_runs/`](../notebooks/thesis_runs/) wrote them. File and column names are in Spanish; the glossary at the end has the usual ones.

Unless said otherwise, WER and CER are corpus-level (total errors / total words or letters) on the whole validation set (1,426 sentences), after normalising the text: lowercase, punctuation removed except apostrophes and hyphens. *Beam* (`beam`, `decoder+ctc`) is beam search with OWSM's decoder and CTC (beam 5, CTC weight 0.3, no external language model). *CTC* (`ctc`, `ctc_greedy`) is greedy CTC decoding, without the decoder.

| Folder | Experiment | In the thesis |
|---|---|---|
| [`phase1_encoder/`](phase1_encoder/) | OWSM's encoder weights against a random encoder | Table 6.1 |
| [`phase1_frontends/`](phase1_frontends/) | Six frontends trained for 40 epochs, plus their cost measured without training | Table 6.2, Figures 6.1 and 6.2 |
| [`phase1_decoders/`](phase1_decoders/) | Four ways of handling OWSM's decoder | Table 6.3, Figure 6.3 |
| [`phase2_chronological/`](phase2_chronological/) | WER per session, and models trained on the first *k* sessions (*k* = 5, 10, …, 40) | Figures 6.4 to 6.11, Table 6.4 |

## Files

**`phase1_encoder/`** (deep frontend ×2, frozen decoder)
- `comparativa_encoder.csv`: the random encoder (run `decoder`) and the encoder fine-tuned from OWSM's weights (run `decoder_enc_preentrenado`), with WER, CER and the 95% confidence interval of the WER. `SENAL_FALSA` is a sanity check on 200 sentences, feeding each one the signal of another sentence: a model that reads the signal should fail completely. The frozen and LoRA variants of Table 6.1 have no CSV.
- `decoder/`, `decoder_enc_preentrenado/`: `epocas.csv` (one row per epoch) and `metricas.csv`.

**`phase1_frontends/`** (random encoder, frozen decoder, 40 epochs)
- `tabla_frontends.csv`: one row per frontend (`lineal` = linear, `profundo` = deep), with its cost measured without training (parameters, GFLOPs per second of signal of the frontend and of frontend + encoder, peak GPU memory, time per batch of 8, encoder latency per sentence) and its results (best epoch, validation accuracy, WER and CER with beam search and with CTC, training hours, beam search time per sentence). `conv_gru_x2` and `conv2d_x4` (OWSM's own convolutional subsampling) were only measured, not trained.
- `coste.csv`: the cost columns alone.
- `<frontend>/`: `epocas.csv`, `predicciones.csv` (one row per validation sentence and method) and `hecho.json` (summary).

**`phase1_decoders/`** (random encoder, deep frontend ×4, 60 epochs)
- `comparativa_decoders.csv`: one row per decoder (`congelado` = frozen, `lora`, `descongelado` = fine-tuned, `aleatorio` = trained from scratch), with trainable and total parameters, best epoch, validation accuracy, WER with its 95% bootstrap interval, the paired difference with the frozen decoder and its interval, CER, CTC results, the fake-signal check, training hours and peak memory.
- `receta.json`: the recipe of this comparison. Its optimisation differs from the final recipe: encoder learning rate 2e-4 (`enc_lr_scale` 0.2), 3,000 warmup steps and gradient clipping at 10.
- `<decoder>/`: `epocas.csv`, `predicciones.csv`, `hecho.json` and the training summary (`entrenamiento.json`, `mejor.json`).

**`phase2_chronological/`** (final recipe, trained on the first *k* sessions)
- `modelos.csv`: one row per model *k*: the date of its last session, sentences to train on and in the reserve, epochs, best epoch (`vueltas_hasta_mejor`: passes over its data until then), accuracy on the reserve, training hours, and WER with beam search and CTC on all the validation set (`todas`), on seen sessions (`vistas`), on future sessions (`futuras`) and on the next session (`siguiente`). `wer_futuras_beam_bloque1` is the phase 1 deep ×4 model, which saw all sessions, on the same future sentences.
- `wer_por_sesion.csv`: WER with beam search on each validation session (rows) for each model (columns `k05` … `k40`), plus `bloque1`, the phase 1 deep ×4 model.
- `evaluacion.csv`: one row per model, sentence and method, with the reference, the hypothesis, the errors and how the sentence relates to that model's training data:
  - `relacion`: `vista` (seen) if its session was in the training data, `futura` (future) if not;
  - `sesiones_despues`, `dias_despues`: sessions and days since the model's last training session (zero or negative for seen sessions);
  - `frase_en_train`: whether the exact sentence is in the model's training data;
  - `solape_max`: the share of the sentence's words found in the most similar training sentence;
  - `palabras_en_train`: the share of its words that appear anywhere in the training data.
- `sesiones.csv`: the 45 sessions, with their date, training and validation sentences, and how many validation sentences already appear in training. `frases_resumen.json` sums it up.
- `k05/` … `k40/`: `epocas.csv` (with the accuracy on the reserve), `predicciones.csv`, `hecho.json` and `entrenamiento.json` of each model.

## Glossary

| Spanish | English |
|---|---|
| `epocas`, `mejor_epoca` | epochs, best epoch |
| `predicciones` | predictions |
| `metodo` (`beam`, `ctc`) | decoding method |
| `sid`, `n_sesion` | session index from 0, session number from 1 (in date order) |
| `frase`, `palabras` | sentence, words |
| `err_w`, `n_w`, `err_c`, `n_c` | word errors and words, letter errors and letters |
| `horas_entrenamiento`, `memoria` | training hours, GPU memory |
| `hecho` | done (summary of a finished run) |
