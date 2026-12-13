# Detecting attacks in encrypted traffic from flow statistics (HIKARI-2021)

ESILV Machine Learning project 2026-2027, CCC Group 1: Firas El Kheshen, Maxence Pinard, Tristan Perrot.

The final report is `report/Report_Class_Group_1.pdf`.

## Data

Download `ALLFLOWMETER_HIKARI2021.csv` from Zenodo record 5199540 (https://zenodo.org/records/5199540) and place it in `data/raw/`. The `data/` folder is not tracked by Git.

## Run (Python 3.12 or 3.13)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/prepare_data.py         # Module 1, Maxence: audit, cleaning, EDA figures
python src/baseline.py             # Module 2, Firas: majority and logistic baselines
python src/imbalance.py            # Module 3, Tristan: imbalance handling on the baseline
python src/models.py               # Module 3, Tristan: tuned random forest, MLP and soft voting
python src/generalization.py       # Module 2, Firas: leave-one-attack-type-out test
python src/sensitivity.py          # Module 1, Maxence: sensitivity to the cleaning choices
python src/final_test.py           # Module 2, Firas: final evaluation on the test set
python src/features.py             # Module 3, Tristan: feature importance and top-k features
python src/errors.py               # Module 1, Maxence: error analysis of the random forest
```

Figures go to `report/figures/` and result tables to `report/results/`. Every script works on the validation set except `src/final_test.py`, the only one that reads the test set.

## Week 2 choices

- The seven identifier columns (indexes, connection ID, IPs, ports) and `traffic_category` are never used as features.
- 34,995 rows labeled normal repeat an attack row exactly: same 79 features and, for every such vector, an attack row with the same source IP, source port, destination IP and destination port. They are the same connection recorded twice, so we keep the attack label and drop the normal copy. This is the "reduce to a single label" option from our Week 1 spec.
- Exact duplicates are then removed, so no feature vector appears in two splits.
- All `XMRIGCC CryptoMiner` flows are NetBIOS broadcasts (ports 137 and 138, no reply packets) from one host, and the same host also sends 2,333 normal flows to port 137. The class looks labeled by host, not by behavior, so it is excluded.
- Split: 70% train, 15% validation, 15% test, stratified on `traffic_category`, seed 42.
- Main metric: PR-AUC on the attack class. The alert threshold is set on validation so that at most 1% of normal flows raise an alert.


## Week 3 results

### Limits of the Week 2 baseline

The logistic regression draws a single linear boundary through 79 skewed and strongly correlated features. At 1% FPR it catches only 31.4% of attacks and 12.6% of Probing flows, so Week 3 moves to non-linear models.

### Models

We tuned a random forest (100 trees) with a grid over `max_depth` (10, 20, none) and `min_samples_leaf` (1, 5), using 3-fold stratified cross-validation on the training set and PR-AUC as the score. Depth 20 with leaf size 1 scored best (CV PR-AUC 0.825). Trees with no depth limit reach 1.000 on the training folds but only 0.813 in cross-validation, which is clear overfitting, so we kept the depth limit. On validation the forest reaches PR-AUC 0.831.

For the model outside the course we chose a multilayer perceptron with two hidden layers (64 and 32 units), trained by backpropagation (Rumelhart, Hinton and Williams, 1986, Nature 323). The inputs go through log(1 + x) and standardization first, because the raw features are heavily skewed, and early stopping holds out part of the training data to stop before overfitting. It reaches PR-AUC 0.795, below the forest.

The soft-voting ensemble averages the probabilities of the logistic regression, the forest and the MLP. It scores 0.824, slightly below the forest alone, and takes 69 seconds to train against 6.5 for the forest, so the random forest is our best model.

### Comparison with the baseline

The random forest beats the logistic baseline on every metric. PR-AUC goes from 0.637 (95% CI 0.622 to 0.650) to 0.831 (0.823 to 0.837), and the intervals do not overlap. At 1% FPR the forest catches 55.8% of attacks against 31.4% for the baseline, and 35.2% of Probing flows against 12.6%. Probing is still the weak spot, and the 0.90 recall target from our Week 1 spec is not reached.

### Attack types never seen in training

We trained each model three times, each time without one attack category, and checked how much of that category it still flags on validation. The forest catches none of Bruteforce, none of Bruteforce-XML and 6.2% of Probing when that type is left out, while it keeps detecting the other attack types. The logistic baseline does no better. A supervised model here only recognises the attack types it was trained on, so a new kind of attack would mostly go unnoticed.

### Sensitivity to the cleaning choices

We retrained the random forest on four versions of the data, with the same split procedure (each version has different rows) and the same 1% FPR threshold rule. With the Week 2 cleaning, PR-AUC is 0.831. Keeping the 34,995 twin rows as normal drops it to 0.325, and recall falls from 55.8% to 0.8%. The normal copies have exactly the same features as the attacks, so they get the same high scores, and the threshold that keeps false alerts under 1% ends up above almost every attack. Keeping the XMRIGCC CryptoMiner flows (0.824) or removing the Background flows (0.828) barely changes the result, so removing the twins is the only cleaning step our results depend on.

### Plan for Week 4

The random forest is our final model. In Week 4 we run it once on the test set, which no script has touched so far, and write the report.

## Week 4 results

### Final test

`src/final_test.py` is the only script that reads the test set, and we ran it once. Each model is trained on the training set, takes its alert threshold from the validation set, and is then scored on the test set.

The random forest reaches a test PR-AUC of 0.827 (95% CI 0.817 to 0.835), close to the 0.831 it had on validation. The threshold set for 1% FPR on validation gives 1.06% FPR on the test set, so it carries over to unseen flows. At that threshold the forest catches 55.6% of attacks (2,870 of 5,163) and raises 515 false alarms. The logistic baseline gets a PR-AUC of 0.635 and catches 31.9%. By attack type, the forest catches 98.6% of Bruteforce, 99.6% of Bruteforce-XML and 35.1% of Probing.

Accepting more false alarms buys more recall: 46.3% at 0.1% FPR, 62.1% at 2% and 77.5% at 5%. Even at 5% we stay below the 0.90 recall target from our Week 1 spec, mostly because Probing only reaches 67.1%.

### Features the forest relies on

We ranked the 79 features by the forest's Gini importance, computed on the training set: how much each feature lowers impurity over all the splits where it is used. `flow_RST_flag_count`, the number of packets carrying the TCP reset flag, comes first. Byte and payload totals follow, along with the backward initial window size. A forest retrained on only the top 10 features reaches a validation PR-AUC of 0.825, against 0.831 with all 79. With the top 5 it drops to 0.732. Many features are near copies of each other (46 pairs have |r| > 0.95) and split their importance between them, so the ranking tells us which kind of information matters more than which exact column.

### Where the forest fails

On the validation set at 1% FPR, 2,275 of the 2,282 missed attacks are Probing, and 482 of the 484 false alarms come from Benign flows. Missed probes and these false alarms look the same in the data: a median duration of 0.26 s, about 10 forward and 13 backward packets. The attacks the forest does catch have a median duration of 3.5 s. Probing and Benign scores overlap between about 0.2 and 0.45, just under the threshold, so lowering it to catch more probes also brings more false alarms, as the test operating points above show. From flow statistics alone, these probes are very hard to tell apart from normal traffic.

## Layout

```
requirements.txt    pinned versions
src/                one script per module
report/             Report_Class_Group_1.pdf (final report), figures, result tables
ai_governance/      
CONTRIBUTIONS.md    module ownership
PROMPT_LOG.md       important AI prompts
AI_AUDIT.md         AI errors we caught and fixed
```
