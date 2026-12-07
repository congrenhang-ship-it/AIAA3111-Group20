---
documentclass: article
fontsize: 11pt
papersize: a4
geometry:
  - margin=25.4mm
mainfont: texgyretermes
mainfontoptions:
  - Extension=.otf
  - UprightFont=*-regular
  - BoldFont=*-bold
  - ItalicFont=*-italic
  - BoldItalicFont=*-bolditalic
sansfont: texgyreheros-regular.otf
monofont: lmmono10-regular.otf
mathfont: latinmodern-math.otf
linestretch: 1.15
colorlinks: true
linkcolor: black
urlcolor: black
header-includes: |
  \usepackage{float}
  \floatplacement{figure}{H}
  \usepackage{caption}
  \captionsetup{font=small,labelfont=bf}
  \setlength{\parskip}{6pt}
  \setlength{\emergencystretch}{3em}
  \setcounter{secnumdepth}{0}
---

\begin{center}
{\Large\bfseries Credit Card Fraud Detection under a Limited Review Budget\par}
\vspace{4pt}
AIAA 3111 Course Project · Group 20
\end{center}

| Group member | Student ID |
|---|---|
| Congren HANG | 50025402 |
| Shuhan SHEN | 50025347 |
| Jingyang YI | 50027058 |
| Zhanlin CHEN | 50024707 |

**Abstract.** A fraud ranking matters most where an investigator’s review list ends. We compare methods at the same capacity on ULB credit card records and two transaction simulators, the Fraud Detection Handbook and PaySim. Weighted logistic regression leads ULB validation at 1%. In the Handbook, brief patterns from recent payments help the list, while the total count hides groups of missed frauds. On PaySim, random forest and Isolation Forest find the same number of frauds at 1% but cover different amounts. We adapt prior methods to chronological holdouts and fixed review budgets to test which gains reach the actual list.

# 1. Introduction

Card issuers monitor transactions for suspected fraud and investigate cases that need follow-up [8]. When staff can check only two of six transactions, moving a fraud from third to second place changes what they find. We evaluate that decision with known test labels after scoring.

- **Set capacity and choose a ranking (§§4.1–4.4).** ULB lets us compare scoring methods, list construction and the value of extra reviews.
- **Test which information helps (§§4.5–4.6).** The Fraud Detection Handbook simulator (Handbook) lets us vary transaction histories and access to labels.
- **Inspect misses and reassess the choice (§§4.7–4.8).** ULB and Handbook reveal blind spots. PaySim tests the same review policy in mobile payments.

## 1.1 Related work

Dal Pozzolo et al. [9] motivate our ULB rebalancing comparison (§4.1). Correa Bahnsen et al. [14] use a cost-based decision threshold. We hold the list size fixed and adapt their transaction-level cost (§4.2). Chugh et al. [11] motivate our PaySim random forest and naive Bayes controls. The simulator’s payment types [3] also suggest a simple priority rule (§4.8).

The Handbook evaluates top-ranked cards [5]. Carcillo et al. [10] find that high-risk querying is a strong baseline and can benefit from semi-supervised learning. We test how spending limited transaction-review slots on exploration affects a short delayed-feedback replay (§4.6).

\clearpage

# 2. Problem formulation

We score each transaction and review the K highest scores, with ties broken by row ID. K is the chosen share of the test set, rounded up to a whole transaction. The primary review budget is 1%. Budgets of 0.1%, 0.5% and 2% show how the results change at other workloads.

# 3. Methodology

## 3.1 Data and chronological partitions

ULB/Worldline [1] contains anonymized measurements, transaction amount and elapsed time. We remove exact duplicates, retaining the original row ID. Customer IDs are unavailable, so we cannot reconstruct customer histories. We use chronological 60/20/20 partitions by row count and keep tied timestamps in the same partition (Table 1).

**Table 1. Chronological partitions. Each cell gives transactions / frauds.**

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| ULB, cleaned | 170,235 / 342 | 56,745 / 57 | 56,746 / 74 |
| Handbook | 292,139 / 1,752 | 145,315 / 1,291 | 145,739 / 1,280 |
| PaySim sample | 379,109 / 326 | 127,377 / 64 | 128,873 / 413 |

The Handbook [2] simulates 60 days of card transactions. We use days 0–29 for training, 30–44 for development and 45–59 for testing. Customer and terminal identifiers link records for feature construction and stay out of the models. Each history uses only transactions strictly earlier than the one being scored.

PaySim [3, 4] simulates mobile-money transactions. We retain a predetermined, label-independent sample of about 10%, split by whole hourly steps. We score requested amounts and transaction types. Balances, account IDs and fraud flags are excluded from the inputs.

## 3.2 Training, validation and test

We fit models on early transactions, select settings on validation and freeze them before scoring later transactions. All methods in a comparison receive the same review budget and are tested on the same rows. Each dataset has its own fitted models. The additional oversampling, review-policy and Handbook analyses reuse inspected test periods and are treated as exploratory.

\clearpage

## 3.3 Ranking methods and review lists

We compare logistic regression (LR), Gaussian naive Bayes, a decision tree and random forest. Weighted LR gives more training weight to fraud. Undersampling removes normal training examples, while synthetic oversampling adds training examples resembling fraud. SMOTE [12] and robROSE [13] are evaluated in the retrospective ULB comparison (Appendix D).

K-means fits groups without fraud labels. The centroid-distance ranking gives higher scores to transactions farther from the center of their group. Isolation Forest (IF) scores how easily random trees isolate a transaction [6]. IF4096 and IF256 use up to 4,096 and 256 training examples per tree, respectively. We select anomaly configurations on a chronological 80/20 split within training.

We compare rankings from models with amount sorting and random selection. Mixed lists allocate a fixed share of the review budget to each ranking and skip duplicates. A separate policy applies a score threshold fixed on validation.

## 3.4 History and robustness

The static Handbook comparisons use weighted LR and IF256 to compare current-transaction fields with 1- and 7-day customer and terminal summaries and their links. An exploratory check adds a feature based on the last three payments. To test label availability, frozen weekly snapshots simulate delays of 0, 1 and 7 days, while a separate daily replay evaluates review feedback after two days. A robustness test removes 0%, 10% or 30% of earlier events from the feature histories while keeping the scored transactions and their labels fixed.

## 3.5 Blind spots and evaluation

We use K-means on ULB and a Gaussian mixture model (GMM) on Handbook to compare the share of fraud found in groups of similar transactions. Apriori rules describe combinations of conditions common among frauds. We measure how often these rules flag fraud outside the model’s review list. Handbook also provides known fraud scenarios for evaluation.

We report frauds found (true positives, TP), normal transactions reviewed (false positives, FP) and frauds missed (false negatives, FN). Precision is the fraud share of the review list, and recall is the share of all fraud found. Average precision (AP) summarizes the ranking over all cutoffs [7]. Amount coverage is the share of total fraudulent transaction value in the list. Our staffing sensitivity uses loss = FP + r × FN, with r the assumed cost of a miss relative to a normal review. Appendix C reports the paired uncertainty and diagnostic checks.

\clearpage

# 4. Experiments and results

## 4.1 Which ranking works at a 1% review budget?

At 568 reviews, weighted LR finds 49 frauds on validation, compared with 47 for random forest. We use weighted LR as the reference for subsequent ULB decisions. On test, both models find the same number of frauds at this workload, although random forest leads in AP (Table 2). For scale, random selection would find fewer than one fraud on average.

**Table 2. ULB test at a fixed budget of 568 reviews across 56,746 transactions, including 74 frauds.**

| Method | AP | TP | FP | Recall (%) | Precision (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 0.6909 | 64 | 504 | 86.49 | 11.27 |
| Decision tree | 0.3012 | 45 | 523 | 60.81 | 7.92 |
| Gaussian NB | 0.0578 | 44 | 524 | 59.46 | 7.75 |
| Random forest | 0.7845 | 64 | 504 | 86.49 | 11.27 |
| Weighted LR (selected) | 0.7475 | 64 | 504 | 86.49 | 11.27 |
| Undersampled LR | 0.3545 | 63 | 505 | 85.14 | 11.09 |
| Centroid distance | 0.0460 | 37 | 531 | 50.00 | 6.51 |
| IF4096 (selected) | 0.0660 | 41 | 527 | 55.41 | 7.22 |

Dal Pozzolo et al. [9] correct probabilities with a monotone transform that preserves an existing ranking. Refitting after undersampling changes the scores themselves. Here, undersampled LR loses AP relative to weighted LR and finds one fewer fraud. SMOTE improves AP over ordinary LR, while the adapted robROSE finds fewer frauds at the same cutoff. Appendix D gives the protocol differences and the original fit failures.

## 4.2 Does the ranking or its value change with capacity?

The tie in Table 2 applies at 1%. With 57 reviews, random forest finds 54 frauds and weighted LR finds 50. Figure 1 shows their convergence as capacity expands, alongside the anomaly baselines.

![Figure 1. Recall and precision across four ULB review budgets. All rankings score the same test transactions. The inset enlarges precision for the two anomaly baselines.](../results/figures/report_budget.pdf){width=100%}

\clearpage

### How many reviews are worth funding?

At the assumed 50:1 miss-to-review cost ratio, 0.5% has the lowest loss among the four tested budgets for weighted LR. Doubling to 1% adds one fraud and 283 normal reviews, raising loss from 771 to 1,004 (Table 3 and Figure 2). Keeping 1% as a shared benchmark lets us compare policies at the same workload within each dataset. The preferred workload depends on the relative cost of misses or the recall a team needs.

**Table 3. Marginal gain when increasing the ULB review budget for weighted LR.**

| Budget | Reviews | Frauds | Normal reviews | Amount (%) | Added fraud / normal |
| --- | --- | --- | --- | --- | --- |
| 0.1% | 57 | 50 | 7 | 57.27 | — |
| 0.5% | 284 | 63 | 221 | 69.37 | +13 / +214 |
| 1% | 568 | 64 | 504 | 69.59 | +1 / +283 |
| 2% | 1,135 | 65 | 1,070 | 69.69 | +1 / +566 |

![Figure 2. ULB fraud count and amount coverage at 1%, and loss across budgets under the assumption loss = FP + 50 × FN.](../results/figures/report_amount.pdf){width=100%}

### Should the same number of reviews target higher-value fraud?

Correa Bahnsen et al. [14] report 23% savings against their random forest baseline when a cost-based threshold can vary the workload. At fixed capacity, a constant review cost cancels, so we rerank by calibrated risk multiplied by amount. At 568 reviews, the product replaces 384 transactions with normal cases, displacing 14 frauds. Amount coverage falls from 69.59% to 68.91%. The smaller budget shows the same pattern. These comparisons apply to the tested score and period.

## 4.3 Can we improve the list without raising capacity?

The budget fixes how many cases we can send to review. We next test whether combining rankings changes which cases those slots cover. Its full union with weighted LR adds one detected fraud but requires 1,036 reviews. With the budget held at 568, validation selects weighted LR alone.

A fixed score threshold addresses a different question. The weighted LR validation cutoff of 0.8043 gives 453 test reviews and 63 frauds. This leaves the staffing workload dependent on later scores, while a capacity-based list fixes the workload in advance.

\clearpage

## 4.4 How much does the ranking depend on labels and individual fields?

Having selected a list policy, we ask what the ranking needs to work. We expose nested fractions of training labels and keep the test transactions and review budget fixed. Table 4 reports the range across three seeds. IF256 is the reference trained without fraud labels.

**Table 4. ULB test results by training-label fraction. Ranges are across three seeds.**

| Labels visible | Mean test AP | AP range | TP range |
| --- | ---: | ---: | ---: |
| 5% | 0.5370 | 0.4397–0.7059 | 55–58 |
| 10% | 0.5958 | 0.5339–0.6786 | 55–60 |
| 25% | 0.7744 | 0.7613–0.7814 | 60–63 |
| 50% | 0.7792 | 0.7524–0.7928 | 63–64 |
| 100% | 0.7475 | 0.7475–0.7475 | 64–64 |

Figure 3 shows that scarce labels make AP sensitive to which cases are labelled. Some partial-label fits score higher in AP than the full-label fit, while the full-label fit consistently matches or exceeds their detection count at 1%. When we shuffle each test field separately, amount has the largest impact on AP. That motivates testing how the amount compares with each customer’s past spending, which ULB cannot link.

![Figure 3. ULB results as training labels become available, and the eight largest permutation effects. Shading shows the seed range, and error bars show standard deviations across permutations.](../results/figures/report_supervision.pdf){width=100%}

\clearpage

## 4.5 Which parts of a transaction history improve the list?

Handbook links earlier customer and terminal payments. The same 1% budget buys about 1.1 slots per fraud here, compared with 7.7 on ULB. Table 5 compares static models with capacity held fixed. Current-transaction LR and amount sorting each find 346 frauds. Broad histories reduce detections, especially for IF (Figure 4).

**Table 5. Handbook static model results by feature view. Each list has 1,458 review slots.**

| Input view | LR AP | LR TP | IF AP | IF TP |
| --- | ---: | ---: | ---: | ---: |
| Current transaction | 0.2692 | 346 | 0.1596 | 334 |
| + Customer history | 0.2233 | 339 | 0.0529 | 222 |
| + Terminal history | 0.2500 | 338 | 0.0205 | 55 |
| + Both histories | 0.2130 | 334 | 0.0294 | 139 |
| Both + relations | 0.2064 | 333 | 0.0229 | 104 |

![Figure 4. Handbook AP and recall at a 1% review budget by feature view. “+Relation” adds customer–terminal relationships to both histories.](../results/figures/report_context.pdf){width=100%}

Broad summaries may dilute useful signals. An exploratory feature tracks whether the customer’s last three amounts were high relative to a training-set benchmark. It raises the both-history LR list from 334 to 351 frauds. Keeping the order gives the same detection count as counting high amounts (Table 6). A separate customer-relative amount ranking also surfaces some different frauds (Appendix B).

**Table 6. Handbook history-based LR with and without three-payment amount patterns.**

| History features | Reviews | Frauds found | AP |
| --- | --- | --- | --- |
| Existing histories | 1,458 | 334 | 0.2130 |
| History + count | 1,458 | 351 | 0.2268 |
| History + order | 1,458 | 351 | 0.2255 |

\clearpage

## 4.6 How stable is the list when information is delayed or missing?

### Labels received after review

The weekly snapshots test what happens if confirmed labels reach training late. At the same 1% budget, the static history model finds 334 frauds, while weekly snapshots using labels delayed by zero, one and seven days find 341, 339 and 340, respectively. The counts are close even at seven days.

The daily replay turns the card-level feedback problem into 100 transaction reviews per day. With a two-day label delay, reserving ten slots for exploration reduces detections relative to a static ranking (Table 7). On this 15-day replay, gains from updates do not recover the detections displaced by exploration.

**Table 7. Handbook feedback replay on days 45–59. Each policy uses 100 reviews per day.**

| Feedback policy | Reviews | Frauds found | By score only |
| --- | --- | --- | --- |
| Static ranking | 1,500 | 346 | 346 |
| Risk-only updates | 1,500 | 345 | 345 |
| Risk + random | 1,500 | 343–344 | 345 |
| Risk + uncertainty | 1,500 | 344 | 345 |

### Earlier transactions missing at scoring time

The preceding tests delay the labels used for fitting. Missing histories instead remove earlier events from the features used for scoring. With 30% of earlier events omitted, IF drops from 139 detections to 77–82, while weighted LR remains at 334–337. Figure 5 shows how each frozen model responds with the scored transactions and review capacity held fixed.

![Figure 5. Handbook robustness to missing earlier events. Shading shows the range across three seeds. Recall uses the same 1% review budget.](../results/figures/report_stress.pdf){width=100%}

\clearpage

## 4.7 Which transactions stay outside the review list?

A stable detection count can conceal large differences in who receives attention. On ULB, K-means groups reveal that weighted LR and IF devote different shares of the same list to each group (Table 8). Apriori offers a second view. The union of 21 rules includes all ten frauds missed by weighted LR, but flags almost the entire test set. Rules help describe misses at a much wider coverage than investigators can handle.

**Table 8. Allocation of the same 568-slot ULB review lists across K-means groups.**

| Cluster | Rows | Frauds | LR reviews / TP | IF reviews / TP |
| --- | ---: | ---: | ---: | ---: |
| 0 | 8,411 | 16 | 54 / 15 | 208 / 13 |
| 1 | 48,335 | 58 | 514 / 49 | 360 / 28 |
| 2 | 0 | 0 | 0 / 0 | 0 / 0 |

The Handbook simulation identifies fraud mechanisms explicitly [2]. In Table 9, weighted LR catches most high-amount frauds but only four transactions from compromised terminals. The rules flag many cases from that mechanism, again at a volume that exceeds capacity.

**Table 9. Counts by Handbook fraud mechanism. Model detections use the global 1% history-based lists.**

| Fraud mechanism | Frauds | LR found | IF found | Covered by rules |
| --- | ---: | ---: | ---: | ---: |
| High amount | 73 | 70 | 7 | 73 |
| Terminal compromise | 800 | 4 | 9 | 650 |
| Leaked credentials | 407 | 260 | 123 | 399 |

The GMM audit avoids relying on the simulator’s scenario definitions. In the lowest-amount group, the history model uses two review slots, both on normal transactions. All 141 frauds in that group remain outside the list. Table 10 shows that the same review policy finds frauds in the other groups. This is a concrete blind spot even when the overall model comparison appears stable.

**Table 10. Handbook history-based LR review list by GMM group. Component 1 is the lowest-amount group.**

| GMM group | Transactions | Frauds | Reviews | Found |
| --- | --- | --- | --- | --- |
| Component 1 | 22,516 | 141 | 2 | 0 |
| Component 2 | 53,800 | 480 | 465 | 115 |
| Component 3 | 69,423 | 659 | 991 | 219 |

\clearpage

## 4.8 Does the review policy carry over to mobile payments?

We refit models on PaySim to test whether the list changes in mobile payments. A 1% budget buys about 3.1 slots per fraud, between ULB and Handbook. Following Chugh et al. [11], we add a 100-tree random forest and Gaussian naive Bayes as retrospective controls, using the same chronological split and only requested amount and transaction type. Table 11 gives the results.

**Table 11. PaySim test at 1,289 reviews. Each method scores 128,873 transactions, including 413 frauds.**

| PaySim method | AP | TP | Precision (%) | Recall (%) |
| --- | ---: | ---: | ---: | ---: |
| Amount | 0.0798 | 94 | 7.29 | 22.76 |
| Weighted LR | 0.0634 | 80 | 6.21 | 19.37 |
| Random forest | 0.0911 | 102 | 7.91 | 24.70 |
| Gaussian NB | 0.0324 | 18 | 1.40 | 4.36 |
| IF256 | 0.0447 | 102 | 7.91 | 24.70 |

Random forest leads in AP and ties IF at 102 frauds. IF covers 79.02% of fraud value, compared with 71.38% for the forest. The amount-only list already consists entirely of transfers and cash withdrawals, so giving those types priority leaves its membership unchanged. The trade-off between the full ranking, the cutoff and the amounts found remains visible even when the best fraud counts tie.

# 5. Conclusion and limitations

**Set capacity and choose a ranking within it.** ULB’s preferred ranking changes with workload. The prior cost model motivates weighting by amount, but this reranking displaces frauds at fixed capacity. Weighted LR stays the validation-selected reference at 1%.

**Test which information earns its place.** Class rebalancing can improve AP without improving the selected list. Handbook shows similar limits for extra history and review feedback. A short amount pattern helps, while using some slots for exploration gives no benefit over the static list in this replay.

**Inspect misses and reassess across settings.** Group and rule audits reveal frauds hidden by overall counts. On PaySim, two methods tie at the cutoff while covering different amounts. Across these studies, we adapt earlier methods to chronological, fixed-capacity comparisons and use only fields available for scoring. Different splits, features and objectives can each influence the results. The evidence covers one short real test period and two simulators.

\label{maintextend}

\clearpage

# 6. Disclosures

## External Collaborators

None

## AIGC Use

OpenAI Codex and ChatGPT were used to refactor and check code, generate and improve figures, refine the report’s formatting and wording while preserving its overall structure, and add references.

# References

[1] L. Liu. *Credit Card Fraud Detection*, Zenodo, v1, 2022. Archive of the ULB/Worldline dataset. DOI: [10.5281/zenodo.7395559](https://doi.org/10.5281/zenodo.7395559).

[2] Fraud Detection Handbook authors. *Transaction data simulator*, in *Reproducible Machine Learning for Credit Card Fraud Detection—Practical Handbook*. [Online chapter](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html). Accessed 7 December 2026.

[3] E. A. Lopez-Rojas, A. Elmir and S. Axelsson. “PaySim: A financial mobile money simulator for fraud detection.” 28th European Modeling and Simulation Symposium, 2016, pp. 249–255. [Proceedings](https://www.msc-les.org/proceedings/emss/emss2016/emss2016_249.html).

[4] E. Lopez-Rojas. *Synthetic Financial Datasets for Fraud Detection*, PaySim1 v2, Kaggle. [Dataset page](https://www.kaggle.com/datasets/ealaxi/paysim1).

[5] Fraud Detection Handbook authors. *Validation strategies*. [Online chapter](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_5_ModelValidationAndSelection/ValidationStrategies.html). Accessed 7 December 2026.

[6] Scikit-learn developers. *IsolationForest API documentation*. [Software documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html). Version 1.9.1. Accessed 7 December 2026.

[7] Scikit-learn developers. *average_precision_score API documentation*. [Software documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). Version 1.9.1. Accessed 7 December 2026.

[8] Hong Kong Monetary Authority. *Supervisory Policy Manual CR-S-5: Credit Card Business*, §5.4, 2006. [Fraud control](https://www.hkma.gov.hk/media/eng/img/key-functions/banking-stability/supervisory-policy-manual/CR-S-5.pdf#page=32).

[9] A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi. “Calibrating Probability with Undersampling for Unbalanced Classification.” IEEE SSCI, 2015, pp. 159–166. DOI: [10.1109/SSCI.2015.33](https://www3.nd.edu/~dial/publications/dalpozzolo2015calibrating.pdf).

[10] F. Carcillo, Y.-A. Le Borgne, O. Caelen and G. Bontempi. “An Assessment of Streaming Active Learning Strategies for Real-Life Credit Card Fraud Detection.” IEEE DSAA, 2017, pp. 631–639. DOI: [10.1109/DSAA.2017.10](https://doi.org/10.1109/DSAA.2017.10).

[11] A. Chugh, A. Patel, M. Prajapati, A. N. K. Zaman and L. Ferdouse. “Financial Fraud Detection Using PaySim and Machine Learning.” IEEE ICMI, 2025, pp. 1–6. DOI: [10.1109/ICMI65310.2025.11141199](https://doi.org/10.1109/ICMI65310.2025.11141199).

[12] N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer. “SMOTE: Synthetic Minority Over-sampling Technique.” Journal of Artificial Intelligence Research 16 (2002), pp. 321–357. DOI: [10.1613/jair.953](https://doi.org/10.1613/jair.953).

[13] B. Baesens, S. Höppner, I. Ortner and T. Verdonck. “robROSE: A robust approach for dealing with imbalanced data in fraud detection.” Statistical Methods & Applications 30 (2021), pp. 841–861. DOI: [10.1007/s10260-021-00573-7](https://doi.org/10.1007/s10260-021-00573-7).

[14] A. Correa Bahnsen, A. Stojanovic, D. Aouada and B. Ottersten. “Cost Sensitive Credit Card Fraud Detection using Bayes Minimum Risk.” IEEE ICMLA, 2013. DOI: [10.1109/ICMLA.2013.68](https://doi.org/10.1109/ICMLA.2013.68).

\clearpage

# Appendix A. Reproducing the results

Use the repository README to obtain the three datasets and install the pinned dependencies. The desktop submission ZIP includes the inputs at the same paths. Run the following command from the project root.

```bash
python code/main.py --reproduce-final --output data/reproduction
```

Run the supplemental Handbook analyses with the pinned transaction file.

```bash
python code/workflows/build_supplement.py data/handbook/v1/transactions.csv --output data/supplement_rebuilt.json
```

| Evidence | File |
|---|---|
| Dataset splits and frozen settings | `results/tables/group_freeze.json` |
| ULB rankings, fixed thresholds and rule coverage | `ulb_test.json` |
| ULB training cluster checks and test list allocation | `results/tables/c_baseline.json` and `c_test.json` |
| ULB label budgets, feature importance, costs and uncertainty | `b_extensions_test.json` and `c_extensions_test.json` |
| Handbook history, delay and robustness | `handbook_test.json` |
| Handbook rule coverage and scenario results | `handbook_d_test.json` |
| PaySim rankings and review outcomes | `paysim_test.json` |
| Supplemental feedback, history patterns and review-list overlap | `data/supplement_rebuilt.json` |

The main command writes test tables to `data/reproduction/results/tables/` and records the checks in `data/reproduction/reproduction.json`. For binning candidates, see `results/tables/d_validation/manifest.json` (ULB) and `data/reproduction/development/tables/handbook_d.json` (Handbook).

Rebuild the ULB value ranking and PaySim rule and classifier comparisons in §§4.2 and 4.8 with `python code/workflows/compare_review_policies.py --output data/review_policy_rebuilt.json`. The script checks the frozen partitions and the original baselines. The output reference is `results/tables/review_policy_comparison.json`.

Reproduce the oversampling comparison in Appendix D using the [archived supplementary materials](https://github.com/congrenhang-ship-it/AIAA3111-Group20/tree/1f1056f463392b37ad7ebecf07e3b9af2c958d2a). The setup instructions and pinned R dependencies accompany the archived experiment and its data checks.

\clearpage

# Appendix B. Supplemental review-list analyses

The Handbook additions reuse the previously examined time split and are exploratory.

**Review feedback (Table 7).** Start with labeled days 0–29 and review 100 transactions per day from day 30. Exploration assigns ten slots to a random draw or the scores closest to 0.5 outside the first 90. Labels from day $d$ become available on day $d+2$. Refitting every third day uses the initial training rows and only the available reviewed labels. Evaluate on days 45–59. The random-policy range uses three seeds.

**Ordered history.** Encode the last three strictly earlier customer transactions within seven days using the training median amount. The unordered version counts high amounts. The ordered version uses eight binary patterns. Rows with fewer than three eligible events have no pattern indicator. Both use the same model and base features.

**Missed groups.** Fit a three-component Gaussian mixture on training log amounts and 1-day customer and terminal counts after scaling. Assign by highest membership and order components by increasing training mean log amount. All rows share the original 1% review list.

**Customer-relative amount.** Divide current amount by the customer’s mean amount over strictly earlier transactions in the last seven days. Put rows without a positive historical mean last and break ties by row ID.

**Table B1. Absolute amount versus customer-relative amount on Handbook.**

| Ranking | Reviews | Frauds found | AP |
| --- | ---: | ---: | ---: |
| Absolute amount | 1,458 | 346 | 0.2693 |
| Customer-relative amount | 1,458 | 255 | 0.1034 |

The two lists share 209 frauds. Relative amount finds 46 outside the absolute-amount list. Combining them would find 392 frauds in 2,526 reviews.

\clearpage

# Appendix C. Additional formal-test diagnostics

**Model settings.** LR and Gaussian naive Bayes use StandardScaler; trees use unscaled inputs. Random forest uses 100 trees. Undersampled LR fits its scaler on 342 fraud and 342 normal rows. The selected IF uses 100 trees and 4,096 samples per tree. The anomaly comparison selects by mean detections at 1%, then AP, on an inner chronological 80/20 training split with seeds 42, 43 and 44.

**Review and rule checks.** List mixtures test five shares for the first ranking, from 0% to 100% in steps of 25 percentage points. The classifier–IF comparison favors a single ranking on a validation tie. For each rule, support is the number of transactions meeting the rule and labelled fraud divided by all transactions. Confidence divides that same count by rule coverage, lift divides confidence by fraud prevalence, and Kulczynski averages confidence and the share of all frauds covered. Rule unions count each payment once.

**Cluster geometry.** On the fixed training sample, $k=3$ has silhouette 0.1537 and seed-agreement ARI 0.5558 versus 0.0669 and 0.1530 at $k=5$. SSE decreases with more clusters. The seed comparison measures agreement on the same unlabeled sample.

**Ranked errors.** Shuffling Amount, V14 and V2 produces the three largest mean AP decreases. One normal transaction ranks third, while a missed fraud ranks 783rd under the selected ULB LR. The shortlist contains ranks 1–568.

**Rule checks.** Apriori uses three equal-width or equal-frequency bins and at most two antecedents. Retained rules cover at least 20 transactions and five frauds and have lift above one in both training and validation. Equal-frequency binning retains 21 ULB and 19 Handbook rules versus 15 and 6 under equal-width binning. A rule can have high lift and low confidence when fraud is rare. Appendix A identifies the detailed rule outputs.

**Table C1. Paired test differences, weighted LR minus IF4096 at 1%.**

| Resampling | AP gap | 95% interval | Recall gap (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Paired rows (500) | 0.6815 | [0.5763, 0.7710] | 31.08 | [20.83, 41.78] |
| Time blocks (200) | 0.6815 | [0.5469, 0.7926] | 31.08 | [18.69, 44.24] |

The block interval is wider for this fixed-model comparison. It accounts for some time dependence by resampling transactions together within blocks.

**Table C2. Handbook test using pre-test rolling snapshots, K=1,458.**

| History LR snapshot | AP | TP at 1% | Recall (%) |
| --- | ---: | ---: | ---: |
| Static | 0.2130 | 334 | 26.09 |
| Weekly, 0 days | 0.2134 | 341 | 26.64 |
| Weekly, 1 day | 0.2138 | 339 | 26.48 |
| Weekly, 7 days | 0.2156 | 340 | 26.56 |

The rolling snapshots only use labels available at their development cutoff. The initial-training cold-start groups include 26 transactions from new customers and no fraud positives, so they do not support a fraud-detection comparison on new entities.

\clearpage

# Appendix D. ULB oversampling under a fixed review budget

The ULB baseline comparison varies how logistic regression handles class imbalance. This retrospective extension asks whether adding synthetic fraud examples makes better use of the same 568 slots. It reuses the deduplicated chronological 60/20/20 split and preserves the natural class mix in validation and test. The project feature view uses all 30 inputs and regularized LR. The paper-style view uses V1–V28 and log(1 + Amount) with unpenalized LR. Resampling and feature scaling use training data only.

SMOTE interpolates among five minority-class neighbors [12]. The robROSE implementation generates examples from robust estimates of the minority distribution [13]. Both approaches increase the 342 training frauds to 3,420 across seeds 42, 43 and 44. The tenfold setting follows the paper’s simulation experiment. Our credit-card comparison uses chronological holdout, log(1 + Amount) and scikit-learn LR. The results apply to that protocol. Validation ranks each method family by mean detections at 568, then mean AP.

The unmodified robROSE pipeline failed on both feature views for all three seeds when the default minimum covariance determinant (MCD) fit returned invalid values. The adapted run retries MCD with deterministic initialization when the original fit is invalid. All six adapted runs completed and retained every original training transaction. The original failures are recorded separately.

**Table D1. ULB validation and retrospective test at 568 reviews. AP is the mean across the three predefined seeds for oversampling. Counts show the seed range when it varies.**

| Feature view | Method | Val. AP | Val. TP | Test AP | Test TP |
| --- | --- | ---: | ---: | ---: | ---: |
| Project (30) | Weighted LR | 0.7727 | 49 | 0.7475 | 64 |
| Project (30) | SMOTE + LR | 0.7019 | 48 | 0.7306 | 63 |
| Project (30) | Adapted robROSE + LR | 0.3873 | 37–42 | 0.5679 | 55 |
| Paper-style (29) | LR | 0.6167 | 48 | 0.6963 | 63 |
| Paper-style (29) | SMOTE + LR | 0.6968 | 48 | 0.7334 | 63–64 |
| Paper-style (29) | Adapted robROSE + LR | 0.4037 | 41–43 | 0.5806 | 54–57 |

The validation choice stays with weighted LR for the project features and favors SMOTE for the paper-style features. With project features, SMOTE improves test AP over ordinary LR (0.691 to 0.731) but finds 63 frauds versus 64. The adapted robROSE fit runs successfully and finds fewer frauds than either. The result describes one previously inspected ULB period and the declared settings.

The source and setup instructions are listed in Appendix A.
