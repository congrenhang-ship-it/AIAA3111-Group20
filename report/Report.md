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

**Abstract.** When a team can review only 1% of transactions, the quality of the review list matters more than any single score. We compare fixed-capacity rankings on ULB card payments and two simulators. Weighted logistic regression leads ULB validation at 1%. In Handbook, a short payment history improves detection, even as some fraud groups remain largely unseen. In PaySim, random forest and Isolation Forest each find 102 frauds in the same number of reviews. Their lists cover about 71% and 79% of fraud amount, respectively. The comparisons show how review capacity, available information and payment setting shape the choice of ranking.

# 1. Introduction

Card issuers monitor large streams of payments and follow up on transactions that may be fraudulent [8]. Fraud is rare, and checking a case can require looking at the payment in context or contacting the cardholder. A team with limited time has to decide which cases to check first. If staff can review two of six payments, moving a fraudulent payment from third to second changes what they find. Moving one from sixth to fourth leaves their workload and detections unchanged.

Published methods address different parts of this problem. Resampling can improve a model’s ordering across many thresholds, while a cost-based threshold can alter the number of alerts it sends. A team that has already fixed its workload needs to know what happens at one cutoff. Every new transaction on that list uses a slot that could have gone to another. A useful-looking gain in overall average precision, a larger payment or a new source of training labels therefore has to be evaluated against the same limited workload.

**We test which ranking, features and review policies improve a fixed-size list on later transactions.** ULB provides the starting comparison of models and budgets. Handbook lets us add customer and terminal histories, simulate delays in receiving labels and check which fraud mechanisms still go undetected. PaySim then tests whether the same ranking choices hold for mobile payments. Figure 1 shows how those decisions fit together.

![Figure 1. Study pipeline. ULB establishes the budget and ranking comparisons, Handbook shows what changes with added information, and the audit and PaySim tests check which choices transfer.](../results/figures/report_pipeline.pdf){width=100%}

## 1.1 Related work

Dal Pozzolo et al. [9] motivate our ULB rebalancing comparison (§4.1). Correa Bahnsen et al. [14] use a cost-based decision threshold. We hold the list size fixed and adapt their transaction-level cost (§4.2). Chugh et al. [11] motivate adding random forest and naive Bayes as PaySim baselines. The transaction types described by the simulator’s authors [3] suggest a simple priority rule (§4.6).

The Handbook evaluates top-ranked cards [5]. Carcillo et al. [10] find that high-risk querying is a strong baseline and can benefit from semi-supervised learning. We test how spending limited transaction-review slots on exploration affects a short delayed-feedback replay (§4.4).

# 2. Problem formulation

We score each transaction and review the K highest scores, with ties broken by row ID. K is the chosen share of the test set, rounded up to a whole transaction. The primary review budget is 1%. Budgets of 0.1%, 0.5% and 2% show how the results change at other workloads.

# 3. Methodology

## 3.1 Data and chronological partitions

ULB/Worldline [1] contains anonymized measurements, transaction amount and elapsed time. We remove exact duplicates, retaining the original row ID. Customer IDs are unavailable, so we cannot reconstruct customer histories. We use chronological 60/20/20 partitions by row count and keep tied timestamps in the same partition (Table 1).

**Table 1. Data splits and review budgets. Split columns give transactions / frauds. Fraud rate refers to the test split.**

| Dataset | Training | Validation | Test | 1% slots (rate) | Main question |
| --- | ---: | ---: | ---: | ---: | --- |
| ULB | 170,235 / 342 | 56,745 / 57 | 56,746 / 74 | 568 (0.13%) | How should we rank transactions and set review capacity? |
| Handbook | 292,139 / 1,752 | 145,315 / 1,291 | 145,739 / 1,280 | 1,458 (0.88%) | Which histories and feedback help, and what gets missed? |
| PaySim | 379,109 / 326 | 127,377 / 64 | 128,873 / 413 | 1,289 (0.32%) | Does the ranking change in mobile payments? |

The Handbook [2] simulates 60 days of card transactions. We use days 0–29 for training, 30–44 for development and 45–59 for testing. Customer and terminal identifiers link records for feature construction and stay out of the models. Each history uses only transactions strictly earlier than the one being scored.

PaySim [3, 4] simulates mobile-money transactions. We retain a predetermined, label-independent sample of about 10%, split by whole hourly steps. We score requested amounts and transaction types. Balances, account IDs and fraud flags are excluded from the inputs.

## 3.2 Training, validation and test

We train on early transactions, choose settings on validation and score a later test period. Each dataset has its own fitted models. Within a dataset, all rankings compete for the same slots. The supplementary oversampling, review-policy and Handbook analyses revisit previously scored test periods.

## 3.3 Ranking methods and review lists

We compare logistic regression (LR), Gaussian naive Bayes, a decision tree and random forest. Weighted LR gives each example a weight inversely proportional to its class frequency, so fraud and normal cases contribute equal total weight to training. Undersampling removes normal examples. SMOTE [12] and robROSE [13] instead add synthetic fraud examples (Appendix D).

K-means fits groups without fraud labels. The centroid-distance ranking gives higher scores to transactions farther from the center of their group. Isolation Forest (IF) scores how easily random trees isolate a transaction [6]. IF4096 and IF256 use up to 4,096 and 256 training examples per tree, respectively. We select anomaly configurations on a chronological 80/20 split within training.

We compare model-based rankings with amount sorting and random selection. Mixed lists allocate a fixed share of the review budget to each ranking and skip duplicates. A separate policy applies a score threshold fixed on validation.

## 3.4 History and robustness

The current-payment view has three features: amount and sine and cosine encodings of time of day. For each of the previous one-day and seven-day windows, the customer view adds the number and mean amount of earlier payments, an indicator for no history, the ratio of the current amount to the earlier mean, and an indicator that the ratio is unavailable. These additions give 13 features. The terminal view adds count, mean amount and a no-history indicator per window, for nine features. The combined view has 19 features. The relation variant adds separate measures of activity in the customer–terminal network; the history windows exclude the payment being scored and all other payments at the same time.

The static Handbook comparisons use weighted LR and IF256 on these views. An exploratory check adds a feature based on the last three payments. To test label availability, frozen weekly snapshots simulate delays of 0, 1 and 7 days, while a separate daily replay evaluates review feedback after two days. A robustness test removes 0%, 10% or 30% of earlier events from the feature histories while keeping the scored transactions and their labels fixed.

## 3.5 Ranking by expected fraud loss

Let S be a list of exactly K transactions, pᵢ the calibrated fraud probability for transaction i, Aᵢ its amount and c the cost of one review. Under a simplified model where a review avoids the full fraudulent amount, the expected loss is

**L(S) = K × c + Σᵢ∉S pᵢ Aᵢ = K × c + Σᵢ pᵢ Aᵢ − Σᵢ∈S pᵢ Aᵢ.**

The first two terms are constant across lists with the same K. Minimizing expected loss therefore puts the K largest pᵢ Aᵢ scores on the list. This adapts the transaction-specific loss in Correa Bahnsen et al. [14] to a fixed workload. We test risk alone, amount alone and their product. The measured amount in a list describes exposure; it cannot establish how much money an investigator could recover.

## 3.6 Blind spots and evaluation

We use K-means on ULB and a Gaussian mixture model (GMM) on Handbook to compare the share of fraud found in groups of similar transactions. The Handbook GMM is fitted on training data using log-transformed, standardized payment amount and one-day activity counts for the customer and terminal. We use the highest posterior probability to assign a payment to one of three groups ordered by training mean amount. The simulator’s fraud-mechanism labels are used separately to explain misses.

Apriori treats binned numerical values as items. We compare three equal-width and equal-frequency bins and keep rules with up to two conditions that meet coverage and lift requirements in both training and validation (Appendix C). At test time we measure which missed frauds the rules flag and how many transactions they flag overall.

We report frauds found (true positives, TP), normal transactions reviewed (false positives, FP) and frauds missed (false negatives, FN). Precision is the fraud share of the review list, and recall is the share of all fraud found. Average precision (AP) summarizes the ranking over all cutoffs [7]. Amount coverage is the share of total fraudulent transaction value in the list. Our staffing sensitivity uses loss = FP + r × FN, with r the assumed cost of a miss relative to a normal review. Appendix C reports the paired uncertainty and diagnostic checks.

# 4. Experiments and results

## 4.1 ULB at 1%: Baselines and resampling

**Weighted LR leads at the validation cutoff.** It finds 49 frauds in 568 reviews, two more than random forest. They tie on test at that budget, and random forest has higher AP (Table 2). A random list of the same size would find fewer than one fraud on average.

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

**The ranking changes before the cutoff.** Dal Pozzolo et al. [9] correct probabilities without changing their order. Refitting on fewer normal examples can change that order. On ULB, undersampled LR finds 25 frauds in the first 57 reviews, compared with 50 for weighted LR. The gap is only one fraud at 568. AP rewards placing frauds early throughout the ranking, so these counts can tell different stories. At the same 568-slot cutoff, SMOTE reaches 0.731 AP and finds 63 frauds; weighted LR reaches 0.748 AP and finds 64. The original robROSE implementation returns an invalid robust covariance estimate on both feature views. The method needs a valid covariance matrix to generate new samples, which can be difficult to estimate in a high-dimensional minority class. A deterministic initialization fallback completes the fit, but the adapted method finds 55 frauds on the 30-feature view (Appendix D).

## 4.2 Review capacity, transaction value and list design

The 1% validation result gives us a starting ranking. Before keeping it, we test whether it still works when staff have fewer slots and whether prioritizing higher-value transactions helps at the same workload. **Capacity changes the ranking comparison.** In the ULB test period, random forest finds 54 frauds in 57 reviews, compared with 50 for weighted LR. The test counts tie at 1% (Figure 2). Weighted LR was selected for 1% using validation. A team staffing a 0.1% queue would need to validate its choice at that quota.

![Figure 2. Recall and precision across four ULB review budgets. All rankings score the same test transactions. The inset enlarges precision for the two anomaly baselines.](../results/figures/report_budget.pdf){width=100%}

### How many reviews are worth funding?

**A larger list can cost more than it saves.** At a 50:1 miss-to-review cost ratio, the lowest tested loss occurs at 0.5%. Expanding to 1% adds one fraud and 283 normal reviews. The larger list therefore costs less than the 0.5% list only when a miss costs more than 283 normal reviews. Figure 3b puts 0.5% first at ratios of 20, 50 and 100. At 300, 1% has the lowest loss of the four tested budgets. We use 1% as a common comparison point across datasets.

![Figure 3. ULB fraud count and amount covered at 1%, and weighted LR loss across budgets. In panel b, r is the assumed cost of a miss relative to a normal review. Stars mark the lowest loss among the tested budgets.](../results/figures/report_amount.pdf){width=100%}

### Should the same number of reviews target higher-value fraud?

**Risk and amount compete for the same slots.** Amount sorting covers almost half the fraud value in Figure 3a but detects only three frauds. Correa Bahnsen et al. [14] use a cost-based threshold that can generate extra alerts for high-value transactions. At fixed capacity, every new alert replaces one already on the list. Multiplying calibrated risk by amount can push a costly, less suspicious payment ahead of a smaller, more suspicious one. In our 568-slot list, all replacements were legitimate. The new list loses 14 frauds and covers less fraud value.

### Combining rankings and setting a cutoff

**The mixed list needs more slots to help.** Taking the union of the IF4096 and weighted LR lists finds one additional fraud at a workload of 1,036 reviews. At the original capacity, validation selects weighted LR alone.

A fixed score cutoff lets the workload vary. The validation cutoff gives 453 reviews and 63 detections on the ULB test period. A fixed-capacity list gives investigators a known workload in advance.

## 4.3 ULB: Label availability and feature importance

The list changes in §4.2 gave no evidence of an improvement at the original capacity. We now ask what supports the ranking that was selected: how many labels it needs, and which inputs it relies on. **The full-label fit catches the most fraud consistently at the cutoff.** Some partial-label fits have higher AP (Figure 4a). Their coefficients can move frauds up in some parts of the ranking and down in others. Across the tested seeds, none of those fits exceeds the full-label count at 1%.

Figure 4b shows that shuffling amount lowers AP more than shuffling any other feature. That gives us a concrete question for Handbook: does comparing an amount with a customer’s earlier payments improve the list? ULB has no account IDs to build that comparison. The simulator lets us test it while keeping the workload fixed.

![Figure 4. ULB results as training labels become available, and the eight largest permutation effects. Shading shows the seed range, and error bars show standard deviations across permutations.](../results/figures/report_supervision.pdf){width=100%}

## 4.4 Handbook: History and review workflow

### Feature views

Handbook lets us separate how a customer usually pays from the characteristics of a single payment. Its 1% list has about 1.1 slots per fraud, so any case promoted by an added feature displaces another. **Broad histories reduce detections for both models.** LR using current information and amount sorting find the same frauds. Adding both histories lowers the LR count (Table 3), while a feature from the last three payments recovers detections.

**Table 3. Handbook static model results by feature view. Each list has 1,458 review slots.**

| Input view | LR AP | LR TP | IF AP | IF TP |
| --- | ---: | ---: | ---: | ---: |
| Current transaction | 0.2692 | 346 | 0.1596 | 334 |
| + Customer history | 0.2233 | 339 | 0.0529 | 222 |
| + Terminal history | 0.2500 | 338 | 0.0205 | 55 |
| + Both histories | 0.2130 | 334 | 0.0294 | 139 |
| Both + relations | 0.2064 | 333 | 0.0229 | 104 |

The amount-only result shows how much information the current payment already carries. The one-day and seven-day summaries share transactions, and averages can smooth over a short burst of high spending. These properties could help explain why broad histories add little to this ranking. In contrast, the three-payment feature records whether recent amounts exceed a training benchmark. **It raises history-based LR from 334 to 351 detections**, and AP rises from 0.2130 to 0.2268 when we count high payments. Keeping their order yields the same detection total. Appendix B gives the customer-relative amount comparison.

### Label delays and missing histories

**The static and daily tests use different review limits.** The feature comparisons form a single 1% list of 1,458 transactions across the full Handbook test period. The 15-day feedback replay instead gives investigators 100 reviews each day, for 1,500 in total. The daily quota lets us test what happens when investigators have to spend today’s slots before new labels arrive.

In a separate delay test at the global 1% budget, weekly retraining gives similar detection counts at zero-, one- and seven-day label delays (Appendix C, Table C2).

Carcillo et al. [10] use active feedback to improve later rankings. In our 15-day replay, giving ten of 100 daily slots to exploration immediately removes ten places from the highest-scoring list. The exploratory labels arrive two days later, leaving fewer days for the updated ranking to recover the cost. Table 4 shows the observed result: the exploration policies catch fewer frauds than the static list.

**Table 4. Handbook feedback replay on days 45–59. Each policy uses 100 reviews per day.**

| Feedback policy | Reviews | Frauds found | By score only |
| --- | --- | --- | --- |
| Static ranking | 1,500 | 346 | 346 |
| Risk-only updates | 1,500 | 345 | 345 |
| Risk + random | 1,500 | 343–344 | 345 |
| Risk + uncertainty | 1,500 | 344 | 345 |

### Earlier transactions missing at scoring time

The label-delay tests change the information used for fitting. Missing histories instead change the inputs used for scoring. With 30% of earlier events omitted, IF drops from 139 detections to 77–82, while weighted LR stays at 334–337. Figure B1 compares the frozen models on the same transactions and review capacity.

**A relative-amount ranking finds a different set of cases.** Ranking by a payment’s size relative to that customer’s prior seven-day mean finds 255 frauds, fewer than the absolute-amount list’s 346. It still finds 46 that the absolute-amount list misses (Appendix B, Table B1). This overlap matters because a lower total can hide useful information about a group of cases that the stronger list rarely sees.

**The effect of broad histories changes with capacity.** With 729 reviews, current-payment LR finds 325 frauds and the model with both histories finds 305. At 2,915 reviews the counts are nearly equal (360 and 359). Customer history alone finds 367 at the wider cutoff. Broad history mainly alters which transactions come early enough for the tight list, and its effect also depends on which history is added (Figure 7a).

## 4.5 Blind spots in the ULB and Handbook review lists

The history and feedback experiments describe changes in total detections. A short payment pattern improves that total, and modest label delays have little effect in the weekly snapshots, but neither result tells us which types of fraud still go unreviewed. **We check three kinds of blind spots:** ULB cluster allocation, known Handbook fraud mechanisms and groups formed from Handbook payment characteristics. In ULB cluster 0, weighted LR finds more frauds than IF with far fewer reviews.

The terminal-compromise scenario labels transactions at a compromised terminal during a 28-day window, irrespective of the amount [2]. In our test set, their median amount is about 41, close to 45 for legitimate payments, and the middle halves of the two distributions overlap. Amount alone offers little separation. History-based LR finds four of the 800 terminal-compromise frauds at 1%. Doubling the list to 2,915 reviews raises that to 10, so the blind spot persists even as the gap in total detections between history and current-payment LR disappears. Figure 5 shows that the rules flag 650 of those frauds. This is broad offline coverage, while the LR and IF counts reflect the same review cap.

![Figure 5. Fraud detected by the 1% LR and IF review lists or flagged by Apriori rules, by Handbook mechanism. Counts at right are cases covered / all fraud in the mechanism. Gray shows fraud left uncovered.](../results/figures/report_mechanisms.pdf){width=100%}

The GMM audit groups payments by observed characteristics. The lowest-amount group receives two reviews and none of its 141 frauds is found (Table 5). Overall detection counts hide this blind spot.

**Table 5. Handbook history-based LR review list by GMM group. Component 1 is the lowest-amount group.**

| GMM group | Transactions | Frauds | Reviews | Found |
| --- | --- | --- | --- | --- |
| Component 1 | 22,516 | 141 | 2 | 0 |
| Component 2 | 53,800 | 480 | 465 | 115 |
| Component 3 | 69,423 | 659 | 991 | 219 |

**Use broad rules for offline diagnosis.** The ULB rule union catches all ten missed frauds but flags almost the entire test set. Alerts at that scale would exceed review capacity. Investigators can instead use the flagged misses to identify patterns for follow-up, such as compromised terminals or low-amount groups. A narrower rule for either group would need its own fixed-capacity test before use.

## 4.6 Reassessing the ranking on PaySim

The card-payment audits tell us which fraud cases current rankings miss. Mobile payments give us a different mix of transactions and a different number of slots per fraud, so we test the same evaluation rule on PaySim. **Random forest and IF tie on detections.** We score the same time-ordered test transactions using requested amount and payment type.

**The tie leaves a choice about what to prioritize.** At 1%, random forest has higher AP, while IF covers 79% of fraud amount versus 71% for the forest. Both find 102 frauds. Amount sorting covers more fraud value than the forest with fewer detections, and the type-priority rule produces the same list (Figure 6).

![Figure 6. PaySim ranking and fraud amount coverage at 1% review capacity. Larger points indicate more detected frauds. The dashed line connects methods for which no other tested method is at least as good on all three metrics and better on one. The values beside markers give detections.](../results/figures/report_paysim_tradeoff.pdf){width=100%}

**The tie occurs at a specific cutoff.** At 645 reviews, random forest finds 95 frauds and IF finds 35. At 2,578 reviews, IF finds 143 and covers about 86% of fraud amount, while the forest stays at 102 and 71%. Amount sorting finds 131 at the widest cutoff. Across all three datasets, changing the budget can change which ranking or feature view is preferred. The PaySim results also show why model comparisons should report the specific workload rather than assuming that a ranking that wins at one cutoff will win at another.

![Figure 7. Detections at three review budgets on Handbook and PaySim. The same fitted rankings are used at all three cutoffs. See Table B4 for exact counts and amount coverage.](../results/figures/report_cross_budget.pdf){width=100%}

\clearpage

**Comparison with published baselines.** At a fixed cutoff, SMOTE’s AP gain does not beat weighted LR in detections, while robROSE needs a numerical fallback [9, 12, 13]. The cost-based method in [14] can vary the workload. At a fixed workload, our amount-weighted list loses 14 detections. The short Handbook replay also gives no gain from exploration [5, 10]. In PaySim, classifier and type-rule comparisons likewise depend on which outcomes are measured [3, 11].

# 5. Conclusion and limitations

**Start with the workload investigators can handle.** The same 1% budget gives 7.7 slots per fraud on ULB, 3.1 on PaySim and 1.1 on Handbook. In the ULB test period, random forest leads under the smallest budget and ties weighted LR at 1%, where validation selected weighted LR. Doubling the budget from 0.5% adds one detection and 283 normal reviews. At the 50:1 cost ratio, the extra workload costs more than the one additional detection saves. On Handbook, even a modest change in which cases receive a slot can affect how many frauds the list finds.

**Check what improves the funded list.** Evaluate models at the actual cutoff on a later test period and report AP alongside detections and fraud amount covered. SMOTE improves AP over ordinary LR, while yielding no gain over weighted LR at 1%. Applying an amount-based reordering within the same budget displaces 14 frauds. On Handbook, the short replay gives no benefit from diverting slots to exploration, while the focused three-payment feature improves the history-based list. These comparisons show why each proposed change needs to earn a place under the same operational constraint.

**Inspect misses before transferring a policy.** The Handbook audit identifies compromised terminals and low-amount payments as distinct blind spots. Broad rules are useful for offline diagnosis because they describe missed cases, but their flag volume exceeds review capacity. In mobile payments, random forest has higher AP, while IF covers more fraud amount at the same detection count. Recheck both on the target workload before choosing which outcome to prioritize.

**Operational choices.** A team reviewing a ULB-like card stream could start with weighted LR at the 1% validation cutoff and benchmark a forest if its available queue is much tighter. On mobile payments, the tested forest is stronger for very short lists, while IF finds more cases and covers more amount at the widest tested budget. Amount sorting gives the team a simple benchmark against both. After choosing a list, the team can audit terminal-linked and low-amount cases separately. Groups and rules can point to cases worth investigating offline, where the rules’ flag volume does not draw staff away from the main queue.

**Limitations.** The additional budget sweep reuses the same inspected chronological test periods and is descriptive. We study one short real credit-card period and two simulators. Cost ratios are assumed, PaySim uses only information available at scoring, and amount covered measures exposure in the list. Estimating loss prevention requires intervention outcomes and institution-specific costs.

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

Run these commands from the project root after installing the pinned dependencies and placing the datasets as described in the README. The submission ZIP includes all three datasets at their default paths.

**Formal experiments.** Rebuild and check the three datasets’ formal results.

```bash
python code/main.py --reproduce-final --output data/reproduction
```

The verification summary is in `data/reproduction/reproduction.json`. Rebuilt tables and figures are in `data/reproduction/results/`.

**Handbook supplemental analyses.** Rebuild the feedback replay, history-pattern comparison and group diagnostics.

```bash
python code/workflows/build_supplement.py data/handbook/v1/transactions.csv --output data/supplement_rebuilt.json
```

**Additional review policies and classifiers.** Rebuild the ULB value ranking, the PaySim rule and classifier comparisons, and the budget sensitivity and terminal-compromise counts for Handbook and PaySim.

```bash
python code/workflows/compare_review_policies.py --output data/review_policy_rebuilt.json
```

Compare the nested budget outputs in the `budget_sweep` fields. Appendix D’s oversampling analysis has separate [reproduction instructions](https://github.com/congrenhang-ship-it/AIAA3111-Group20/tree/1f1056f463392b37ad7ebecf07e3b9af2c958d2a), including the pinned R dependencies.

\clearpage

# Appendix B. Supplemental review-list analyses

The Handbook additions reuse the previously examined time split and are exploratory.

**Review feedback (Table 4).** Start with labeled days 0–29 and review 100 transactions per day from day 30. Exploration assigns ten slots to a random draw or the scores closest to 0.5 outside the first 90. Labels from day $d$ become available on day $d+2$. Refitting every third day uses the initial training rows and only the available reviewed labels. Evaluate on days 45–59. The random-policy range uses three seeds.

**Ordered history.** Encode the last three strictly earlier customer transactions within seven days using the training median amount. The unordered version counts high amounts. The ordered version uses eight binary patterns. Rows with fewer than three eligible events have no pattern indicator. Both use the same model and base features.

**Missed groups.** Fit a three-component Gaussian mixture on training log amounts and 1-day customer and terminal counts after scaling. Assign by highest membership and order components by increasing training mean log amount. All rows share the original 1% review list.

**Customer-relative amount.** Divide current amount by the customer’s mean amount over strictly earlier transactions in the last seven days. Put rows without a positive historical mean last and break ties by row ID.

**Table B1. Absolute amount versus customer-relative amount on Handbook.**

| Ranking | Reviews | Frauds found | AP |
| --- | ---: | ---: | ---: |
| Absolute amount | 1,458 | 346 | 0.2693 |
| Customer-relative amount | 1,458 | 255 | 0.1034 |

The two lists share 209 frauds. Relative amount finds 46 outside the absolute-amount list. Combining them would find 392 frauds in 2,526 reviews.

**Missing-history stress test.** Figure B1 gives the full AP and recall curves for the fixed Handbook models.

![Figure B1. Handbook robustness to missing earlier events. Shading shows the range across three seeds. Recall uses the same 1% review budget.](../results/figures/report_stress.pdf){width=100%}

\clearpage

### Supplementary result tables

**Table B2. Counts by Handbook fraud mechanism. Model detections use the global 1% history-based lists.**

| Fraud mechanism | Frauds | LR found | IF found | Covered by rules |
| --- | ---: | ---: | ---: | ---: |
| High amount | 73 | 70 | 7 | 73 |
| Terminal compromise | 800 | 4 | 9 | 650 |
| Leaked credentials | 407 | 260 | 123 | 399 |

**Table B3. PaySim test at 1,289 reviews across 128,873 transactions, including 413 frauds.**

| PaySim method | AP | TP | Precision (%) | Recall (%) |
| --- | ---: | ---: | ---: | ---: |
| Amount | 0.0798 | 94 | 7.29 | 22.76 |
| Weighted LR | 0.0634 | 80 | 6.21 | 19.37 |
| Random forest | 0.0911 | 102 | 7.91 | 24.70 |
| Gaussian NB | 0.0324 | 18 | 1.40 | 4.36 |
| IF256 | 0.0447 | 102 | 7.91 | 24.70 |

**Table B4. Budget sensitivity for Handbook and PaySim. Each cell gives detections / fraud amount covered (%). The review counts are 729, 1,458 and 2,915 on Handbook and 645, 1,289 and 2,578 on PaySim.**

| Budget comparison | 0.5% | 1% | 2% |
| --- | ---: | ---: | ---: |
| Handbook · Current-payment LR | 325 / 67.8 | 346 / 70.0 | 360 / 71.4 |
| Handbook · Customer LR | 318 / 66.1 | 339 / 68.3 | 367 / 71.3 |
| Handbook · Terminal LR | 317 / 66.7 | 338 / 69.1 | 354 / 70.7 |
| Handbook · Customer + terminal LR | 305 / 64.5 | 334 / 67.9 | 359 / 70.4 |
| PaySim · Weighted LR | 58 / 63.1 | 80 / 72.0 | 104 / 78.6 |
| PaySim · Amount | 69 / 68.6 | 94 / 77.1 | 131 / 85.0 |
| PaySim · Random forest | 95 / 68.1 | 102 / 71.4 | 102 / 71.4 |
| PaySim · IF256 | 35 / 34.6 | 102 / 79.0 | 143 / 86.4 |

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

The rolling snapshots only use labels available at their development cutoff.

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

The validation choice stays with weighted LR for the project features and favors SMOTE for the paper-style features. With project features, SMOTE improves test AP over ordinary LR (0.691 to 0.731) but finds 63 frauds versus 64. The adapted robROSE fit runs successfully and finds fewer frauds than either. This comparison reuses the same ULB test split at the fixed review budget.

The source and setup instructions are listed in Appendix A.
