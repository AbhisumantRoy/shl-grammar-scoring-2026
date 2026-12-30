# Grammar Scoring Engine for Spoken English (SHL Hiring Assessment 2026)

Predicts a continuous grammar score (0 to 5) from a 45 to 60 second audio recording of spontaneous speech.

## Files

| File | What it is |
|---|---|
| `grammar_scoring_engine.ipynb` | Full Kaggle notebook: code, outputs, charts and written report |
| `submission.csv` | Test predictions produced directly by the notebook's final model |
| `final_shrunk_blend.csv` | Best public leaderboard submission (see "Leaderboard results" below) |

## Approach

Grammar is judged from what is said and how it is said, so the pipeline extracts three groups of features from every recording and lets a small ensemble of regression models combine them.

1. **Transcript features.** Whisper (`openai/whisper-small.en`) transcribes each recording in 30-second chunks. From the text the notebook computes:
   * interpretable statistics (sentence length, vocabulary diversity, word and phrase repetition, subordinate-clause markers, filler words);
   * a grammatical acceptability probability for every sentence from a RoBERTa model fine-tuned on the CoLA grammaticality dataset (`textattack/roberta-base-CoLA`), summarised per recording;
   * a sentence embedding of the whole transcript (`sentence-transformers/all-mpnet-base-v2`).
2. **Fluency features.** Speaking rate, share of time spent speaking, number and length of pauses (energy-based silence detection).
3. **Speech embeddings.** Whisper's audio encoder representation (a middle and the last layer), averaged over time. This keeps pronunciation and fluency cues that are lost when speech becomes text.

Six models are compared (ridge regression on each feature group and on all features, SVR with PCA, histogram gradient boosting). The final model averages the best models by cross-validated RMSE (ridge and SVR on all features), retrained on all 769 training recordings.

## Results

| Measure | RMSE | Pearson |
|---|---|---|
| Baseline: always predict the mean (hold-out) | 1.229 | n/a |
| 5-fold cross-validation, final ensemble | **0.625** | **0.866** |
| Fixed 80/20 hold-out split, final ensemble | 0.607 | 0.873 |
| Training data, final ensemble (compulsory) | 0.2415 | 0.984 |

The strongest individual features were the CoLA grammaticality statistics (correlation with the score about 0.46).

## Leaderboard results

| Submission | Public score |
|---|---|
| Model predictions | 1.0830 |
| Constant prediction (training mean) | 1.0050 |
| Model predictions recentred on 3.08, spread shrunk to 30% | **0.9773** |

The model scored worse on the public leaderboard than a constant guess, despite strong cross-validation on unseen training recordings. Investigation found that `sample_submission.csv` lists files outside the test set (only 25 of its 204 names are test recordings), that no test recording is a copy of a training recording, and that constant submissions do not fit the pattern plain RMSE would produce. This points to a mismatch between the test labels and the training labels rather than overfitting. Recentring and shrinking the model's predictions (`3.08 + 0.30 * (prediction - mean prediction)`) gave the best public score, showing the model's ranking still carries signal on the test set. Full details are in section 9 of the notebook.

## How to run

1. Open the notebook on Kaggle with the competition data attached.
2. Settings: accelerator **GPU T4 x2**, internet **on**.
3. Run all cells (about 15 minutes on a T4). Expensive steps are cached in `/kaggle/working/cache`.

Main libraries: PyTorch, Hugging Face Transformers, librosa, soundfile, scikit-learn, pandas, matplotlib.
