# Archive

Material from the development stage, before the final experimental design. It's kept for traceability, and its numbers are not comparable with the ones in the main README: most of these runs used earlier versions of the system (CTC-only models, KenLM decoding, ten sessions instead of 45, other frontends).

The notebooks behind the thesis results are not here: they're in [`notebooks/thesis_runs/`](../notebooks/thesis_runs/), and their outputs in [`results/`](../results/).

- `notebooks/`: successive versions of the training notebook, from the first Colab port to the sweeps that led to the final recipe.
- `main_src/`: notebooks and shared code (`espnet_eeg.py`) of an earlier ablation framework, organised in blocks A to J. `INDICE_EXPERIMENTOS.md` explains the blocks.
- `results/`: raw outputs of those runs (`config.yaml`, `epocas.csv`, KenLM results), the run catalogues (`resultados.csv`, `tabla_resumen.csv`, `catalogo_*.csv`) and the figures and tables of an earlier draft of the thesis.

Some runs worth knowing about:

- **CTC-only models, without the attention decoder** (`results/ctc_only_final/`): the best word-level model (`best_word`) reached a WER of 0.262 with greedy CTC and 0.243 with a trigram language model, and the character-level one (`best_char`) 0.533 greedy and 0.418 with a bigram (`metricas_lm.csv`; `oraculo` is the best hypothesis in the n-best list). They come from the CTC-only stage of `main_src/`. The thesis runs start from `best_word`'s deep frontend and settings.
- **With and without a per-session input layer**: `results/sinSesion_*` and `results/conSesion_*` (10 sessions), and `results/E1hoIdent_*`, `E2hoMedia_*` and `E3hoSinSes_*`, tested on 5 sessions left out of training (session layer initialised as the identity, as the mean of the other sessions, or no session layer). The final recipe has no session layer: it only exists for days with training data.

Run folders keep their original experiment tag, so they still match the catalogues. Most files and comments are in Spanish.
