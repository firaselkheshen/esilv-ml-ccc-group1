# Prompt log

Five high-stakes interactions, at least one per member (the brief asks for 4 to 6, the guidelines for 3 to 5). Each entry gives the exact prompt and the constraints we set: expected output, assumptions and leakage guardrails. Routine prompts (syntax, plotting, wording) are not logged.

## P1. Review of the earlier repository (Firas El Kheshen)

- Date and tool: 3 December 2026, Claude.
- Purpose: check the Week 2 code before submission and fix what was wrong.
- Exact prompt (first message): "heres our week 2 repo (src/ and results/STEP2.md). review it like a strict marker would, check the cleaning, split, the 1% FPR threshold and metrics and tell us whats wrong or not justifed. dont change the code yet just list the problems first"
- Follow-up prompt: "can you check the conflicting label vectors against the id columns? iff the normal and attack row are the same connection drop the normal one in prepare data.py, after rerun baselines and add bootstrap CIs + recall (each cattegory) in evaluation.py"
- Constraints given: keep the module owners and file names, no feature vector allowed in two splits, results on validation only, numbers reported exactly as the scripts print them.
- Output used: `find_twins` in `src/prepare_data.py`, `bootstrap_ci` and per-category recall in `src/evaluation.py`, and the new `results/validation_baselines.csv` (PR-AUC 0.637, 31.4% recall at 1% FPR). The error it revealed is A1 in `AI_AUDIT.md`.

## P2. Tuning the random forest (Tristan Perrot)

- Date and tool: 4 December 2026, Codex (ChatGPT).
- Purpose: tune a random forest on the training set without touching validation.
- Exact prompt (first message): "write a tuneforest function in src/models.py. RF 100 trees (if thats fgood), gridsearch on max depth and min samples leaf, scoring average_precision (PR-AUC is our main metric to use). 3 fold stratified cv on train only. save the cv table in report/results and best params somwhere so other scripts can reuse them without rerunning, its slow on my laptop"
- Follow-up prompt: "best is max_depth 20 but None is realy close, is the unlimited depth one overfitting? how can i show it from the grid search for the report"
- Constraints given: `n_jobs=-1`, `random_state=42`, a grid small enough to run in a few minutes, validation never used in the search.
- Output used: `tune_forest` with `return_train_score=True`, `report/results/grid_forest.csv` and `forest_params.json` (depth 20, leaf size 1, CV PR-AUC 0.825). The table shows 1.000 on the training folds against 0.813 in cross-validation for unlimited depth. We wrote the overfitting paragraph in the README ourselves from that table.

## P3. MLP as the model outside the course (Tristan Perrot)

- Date and tool: 6 December 2026, Codex (ChatGPT).
- Purpose: add a model not covered in class and preprocess its inputs properly.
- Exact prompt (first message): "we need 1 model we didnt see in class, im thinking about sklearn MLP (saw it before). our 79 features are very skewed so wich preprocessing before it? give me a pipeline i can put in build_models next to the forest"
- Follow-up prompt: "its taking forever to train and i get ConvergenceWarning, should i use early stopping? also need a real reference for backprop for the report, the original paper not a blog post"
- Constraints given: scikit-learn only (no PyTorch), seed 42, evaluated with the same `evaluate()` as the other models, log transform and scaling inside the pipeline so they are fitted on the training set only.
- Output used: the `mlp` pipeline in `build_models` (log(1 + x), standardization, hidden layers of 64 and 32, early stopping) and the Rumelhart, Hinton and Williams (1986) reference, which we checked ourselves before citing. PR-AUC 0.795 on validation.

## P4. Sensitivity to the cleaning choices (Maxence Pinard)

- Date and tool: 6 December 2026, Codex (ChatGPT).
- Purpose: measure how much the best model depends on the Week 2 cleaning.
- Exact prompt (first message): "week 3 im checking how much our results depends on the week 2 cleaning. retrain best model on 4 versions of the data: our normal cleaning, twins kept as normal, miner class kept, background is removed. same split same thresshold rule. can you write src/sensitivity.py and reuse find_twins from prepare_data.py"
- Follow-up prompt: "load_splits only read the parquet so i cant pass my variants. smallest change that dont break baseline.py and imbalance.py?"
- Constraints given: the clean parquet file and the output of `prepare_data.py` stay unchanged, same seed and stratified 70/15/15 split, no variant touches the test set.
- Output used: `src/sensitivity.py`, the optional `df` argument of `load_splits` in `src/evaluation.py`, and `report/results/sensitivity.csv`.

## P5. Final evaluation on the test set (Firas El Kheshen)

- Date and tool: 7 December 2026, Claude.
- Purpose: run the best model once on the test set without leaking anything from it into the choices.
- Exact prompt (first message): "to week 4 we have to use the test set now. we need src/final_test.py: train majority baseline, logistic and our best model, take our thresshold on validation with the 1% FPR rule we put, and only after score the test set. same metrics and bootstrap CIs as evaluate, recall per category and confusion matrix fig. it run only once, no tuning after"
- Follow-up prompt: "should we refit on train+val before the test? more data sounds better no?"
- Constraints given: no parameter, threshold or model choice taken from the test set, same split and seed 42, result written once to `report/results/test_final.csv`.
- Output used: `src/final_test.py`, `test_final.csv` and `report/figures/confusion_test.png`. We kept training on the training set only, so the validation threshold stays honest. On test the forest gets PR-AUC 0.827 (95% CI 0.817 to 0.835) against 0.635 for the logistic baseline.
