---
documentclass: article
fontsize: 11pt
papersize: a4
geometry:
  - margin=20mm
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
linestretch: 1.04
colorlinks: true
linkcolor: black
urlcolor: black
header-includes: |
  \usepackage{float}
  \floatplacement{figure}{H}
  \usepackage{caption}
  \captionsetup{font=small,labelfont=bf}
  \setlength{\parskip}{4pt}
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

**Abstract.** When investigators can review only a small share of card payments, which transactions should they check first? We give each ranking the same review capacity. On the chronological ULB test set, the weighted logistic regression selected on validation finds 64 of 74 frauds in 568 reviews. Increasing its list from 284 to 568 adds one fraud and 283 normal transactions. Using Handbook and PaySim, we test how the ranking responds to different information and a different payment setting. We then use association rules and clustering to see what the review list misses. These comparisons help a team set a workable review capacity, choose a ranking at that capacity and check when the choice needs revisiting.

# 1. Introduction

Card issuers monitor payments for possible fraud and investigate cases that need follow-up [8]. Our task is to decide which payments staff should check first when review time is limited. Suppose B and E are the two frauds among six payments and staff can check only two. The list B, E finds both. The list B, C finds only one even if E ranks third. We use known test labels after scoring to count what each list would find.

We follow the review list from construction to diagnosis:

- Set a review capacity and choose a ranking (§§3–4.4). ULB shows how the preferred ranking changes with staffing and whether putting more weight on expensive fraud helps.
- Test changes in information and workflow (§§4.5–4.6). Handbook links transactions to customers and terminals, so we can test which past information and review feedback improve a list of the same size.
- Check blind spots and re-evaluate the choice (§4.7). Handbook shows what the list misses, and PaySim tests whether a simpler queue can compete when the payment setting changes.

## Related Work

Dal Pozzolo et al. (IEEE SSCI) studied undersampling and calibration on ULB [9]. This motivates our LR rebalancing comparison. We extend it with SMOTE [12] and robROSE [13], then compare the number of frauds in the same 568 review slots (§4.1 and Appendix D).

Carcillo et al. (IEEE DSAA) studied how investigators can use limited feedback [10]. The Handbook evaluates the top k cards [5]. Section 4.6 adapts this to 100 transaction reviews a day and tests whether reserving some slots for exploration improves later rankings.

Correa Bahnsen et al. [14] account for the amount of each missed fraud. We adapt their cost model to a fixed number of reviews (§4.4). Chugh et al. (IEEE ICMI) compare PaySim classifiers [11]. The EMSS simulator [3] also motivates a transaction-type rule to compare with learned scores (§4.7).

# 2. Problem formulation

Each transaction has features $x_i$, a label $y_i\in\{0,1\}$ and a stable row ID. A method returns a risk score $s_i$. For $N$ transactions and budget $q$, we review $K=\lceil Nq\rceil$ records, ordered by decreasing score and then increasing row ID. The primary budget is 1% of the test transactions. Budgets of 0.1%, 0.5% and 2% let us measure what extra reviews buy.

\clearpage

# 3. Methodology

## 3.1 Data acquisition and preprocessing

We use the fixed ULB/Worldline CSV archived on Zenodo [1]. It contains 284,807 transactions and 492 frauds. Time records elapsed seconds and V1–V28 are anonymous PCA components. The file has no missing values or customer IDs that link payments. Exact duplicates across the 31 original fields are merged, retaining the first source row: 1,081 extra records, including 19 frauds, are removed. This record-based policy produces 283,726 transactions and 473 frauds. Extreme amounts are retained.

Transactions are sorted by Time and original row ID. Boundaries target 60/20/20 by row count; equal timestamps enter the later partition together. The ULB ranges are 0–120,392 seconds for training, 120,393–145,233 for validation, and 145,234–172,792 for test. The 30 numerical inputs exclude the label and row ID. Scaling is fitted within each model's training data.

**Table 1. Chronological partitions; each cell is transactions / frauds.**

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| ULB, cleaned | 170,235 / 342 | 56,745 / 57 | 56,746 / 74 |
| Handbook | 292,139 / 1,752 | 145,315 / 1,291 | 145,739 / 1,280 |
| PaySim sample | 379,109 / 326 | 127,377 / 64 | 128,873 / 413 |

Handbook [2] simulates 60 days with 5,000 customers, 10,000 terminals and fixed seeds. Customer and terminal IDs link earlier payments to the current one. Days 0–29 train the static models, days 30–44 support development, and days 45–59 form the test. Current features are Amount and sine/cosine time encodings. Customer and terminal histories use preceding 1-day and 7-day counts, mean amounts and availability indicators; customer features also compare the current amount with previous spending. The four views have 3, 13, 9 and 19 features. Histories use $[t-w,t)$, so transactions at the same timestamp cannot enter one another's history. IDs support joins and grouping; they are excluded from model features.

PaySim [3,4] simulates mobile-money transfers. A fixed sample independent of fraud labels retains 635,359 of 6,362,620 records from the v2 archive (about 10%). Time steps remain intact across the chronological split. Models use requested Amount and one-hot transaction type; balance fields, IDs and the system flag are excluded. The three datasets are fitted and evaluated separately.

## 3.2 Experimental sequence

We fit scores on early transactions, select settings on validation and freeze them for test. Each ranking gets the same number of slots within a dataset. At the primary 1% budget, ULB classifier selection uses validation fraud count, then AP if tied. Simple queues sort by amount or use random selection as a benchmark. The review policy sets capacity, admission by score or rank, and any quotas. In Handbook, earlier payments update history features while the fitted models stay fixed.

\clearpage

## 3.3 Classification, clustering and anomaly detection

**Classification.** We compare logistic regression (LR), Gaussian naive Bayes, a decision tree and random forest. Ordinary, class-weighted and undersampled LR test three ways to train on the same imbalanced data. Validation selects the classifier with the most frauds in the top 1%, using AP to break ties.

**Clustering and anomaly scores.** Both methods fit without fraud labels. K-means groups similar transactions and can rank them by distance from their assigned cluster center. Isolation Forest (IF) ranks transactions by how easily random trees isolate them [6]. An earlier training split selects the configurations at the same review budget. We use the clusters again to see which groups get few slots (§4.2 and Appendix C).

**Review combinations.** A mixed list gives part of the same budget to each ranking, skipping duplicates. The validation-selected classifier–IF list uses all slots for weighted LR.

## 3.4 Context, rules and evaluation

Handbook lets us add past activity to the current payment. We use 1- and 7-day summaries and links between customers and terminals. We compare LR, which learns from labels, with IF256, which can fit without them. Development LR updates on days 30/37/44 use a 30-day sliding window and 0/1/7-day label delays [5]. Saved snapshots stay fixed in test. History stress tests omit 0/10/30% of source events from later histories with seeds 42/43/44; current transactions and labels stay present.

Apriori finds recurring combinations of feature ranges. We keep rules associated with fraud in training and validation and then inspect which test frauds those rules flag outside the review list. Their coverage shows whether a rule is narrow enough to guide review (§4.7 and Appendix C).

Evaluation compares frauds found, false alerts, precision and recall at the same list size. AP summarizes the full ranking [7]. We also report fraud amount covered and compare the assumed cost of missed fraud with the cost of normal reviews. Appendix C describes the uncertainty and rule checks.

\clearpage

# 4. Experiments and results

## 4.1 Which ranking finds more fraud at the same capacity?

**Table 2. Formal ULB test, 56,746 transactions and 74 frauds; K=568.**

| Method | AP | TP | FP | Recall (%) | Precision (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 0.6909 | 64 | 504 | 86.49 | 11.27 |
| Decision tree | 0.3012 | 45 | 523 | 60.81 | 7.92 |
| Gaussian NB | 0.0578 | 44 | 524 | 59.46 | 7.75 |
| Random forest | 0.7845 | 64 | 504 | 86.49 | 11.27 |
| Weighted LR (selected) | 0.7475 | 64 | 504 | 86.49 | 11.27 |
| Undersampled LR | 0.3545 | 63 | 505 | 85.14 | 11.09 |
| Cluster distance | 0.0460 | 37 | 531 | 50.00 | 6.51 |
| IF4096 (selected) | 0.0660 | 41 | 527 | 55.41 | 7.22 |

Start with the same 568 review slots. Weighted LR finds 64 of 74 frauds, so staff would also review 504 normal payments and miss 10 frauds. The two baselines fitted without labels find fewer: 41 for IF4096 and 37 for centroid distance. IF4096 improves on the 26 found by IF256. Recall is 86.49% for weighted LR and 55.41% for IF4096.

At 568 reviews, validation gave weighted LR 49 frauds and random forest 47. Both find 64 on test, although the forest leads in AP. A retrospective check at the same capacity gives weighted LR 64, SMOTE 63 and the numerically adapted robROSE 55. Extra synthetic cases did not improve the shortlist (Appendix D).

![ULB test recall and precision across the four fixed budgets. The methods and models are frozen; each curve uses the same transactions at each budget.](../results/figures/report_budget.pdf){width=100%}

At 57 reviews, weighted LR finds 50 frauds and IF4096 finds none. At 284 reviews, weighted LR finds 63, one fewer than at 568. A random 568-slot list is expected to find 0.74 frauds.

\clearpage

## 4.2 Can the list change without adding work?

IF trails weighted LR on ULB. It may still flag cases the classifier misses, since it scores unusual payments without fraud labels. The 1% lists share 100 payments and 40 frauds. LR finds 24 frauds unique to its list and IF finds one. Their union finds 65 in 1,036 reviews. With 568 slots, the validation-selected blend uses weighted LR alone and finds 64. The anomaly-only blend uses IF alone.

An overall detection count can hide which groups receive reviews. Table 3 shows where the two 568-slot lists spend their capacity across the same K-means groups.

**Table 3. ULB test groups and allocation of the global 1% review list.**

| Cluster | Rows | Frauds | LR reviews / TP | IF reviews / TP |
| --- | ---: | ---: | ---: | ---: |
| 0 | 8411 | 16 | 54 / 15 | 208 / 13 |
| 1 | 48335 | 58 | 514 / 49 | 360 / 28 |
| 2 | 0 | 0 | 0 / 0 | 0 / 0 |

The two rankings spend their slots differently across occupied groups. This suggests a second check after comparing total detections: which groups receive little attention? The Handbook GMM analysis applies the same check (§4.7 and Appendix B).

Another way to build a list is to keep a fixed score cutoff. Table 4 applies the cutoff chosen on validation to later ULB payments.

**Table 4. Frozen validation thresholds on the ULB test segment.**

| Method | Frozen threshold | Reviews | TP | Review rate (%) |
| --- | ---: | ---: | ---: | ---: |
| Weighted LR | 0.8043 | 453 | 63 | 0.80 |
| IF4096 | 0.5318 | 374 | 36 | 0.66 |

The fixed LR threshold uses 453 reviews to find 63 frauds. A threshold fixes the score cutoff, so workload can change over time. The top-$K$ rule fixes the number of reviews. Hourly outputs distinguish each hour’s own top-$K$ list from the portion of the global list allocated to that hour.

\clearpage

## 4.3 How much does the ranking rely on labels and features?

Weighted LR learns from known fraud and normal examples. To test how many labels it needs, we let it see nested 5/10/25/50/100% subsets of the training set, with ceiling counts within each class. The original labels control class composition, and LR trains on the visible subset. IF256 provides a reference fitted on all training features without fraud labels. The test set and review capacity stay fixed.

**Table 5. ULB label experiment on the formal test set; three mask seeds.**

| Labels visible | Mean test AP | Three-seed AP range | TP range at 1% |
| --- | ---: | ---: | ---: |
| 5% | 0.5370 | 0.4397–0.7059 | 55–58 |
| 10% | 0.5958 | 0.5339–0.6786 | 55–60 |
| 25% | 0.7744 | 0.7613–0.7814 | 60–63 |
| 50% | 0.7792 | 0.7524–0.7928 | 63–64 |
| 100% | 0.7475 | 0.7475–0.7475 | 64–64 |

![ULB formal test: label-availability curves and the fixed LR's eight largest permutation effects. Shading is the three-seed range; error bars on importance are standard deviations over five permutations.](../results/figures/report_supervision.pdf){width=100%}

The 5% setting has an AP range of 0.4397–0.7059, showing sensitivity to the few sampled frauds. At the 1% review budget, the 25% setting finds 60–63 frauds, the 50% setting finds 63–64, and the full-label fit finds 64. The 25% and 50% settings have higher mean AP than the full-label fit on this split. The pattern therefore depends on whether we judge the whole ranking or count the frauds found within the review budget.

To see which fields support the ranking, shuffle a single test column and score again with the same fitted model. Shuffling amount lowers AP by 0.3695 on average, the largest drop. Appendix C gives other feature effects and two ranked errors.

\clearpage

## 4.4 What do extra reviews buy?

Random forest leads weighted LR when staff have 57 slots, but the two tie at 568. Once a ranking is chosen, two decisions remain. Table 6 keeps weighted LR fixed and asks how many slots to fund. The loss-based comparison keeps the number of slots fixed and asks which transactions to put in them.

![ULB formal test: count and amount coverage at 1%, and loss across budgets for the fixed FN:FP cost ratio of 50:1.](../results/figures/report_amount.pdf){width=100%}

Doubling the weighted LR queue from 284 to 568 finds one extra fraud and adds 283 normal reviews. Under the assumed 50:1 cost ratio, that raises loss from 771 to 1,004. Fraud amount coverage moves from 69.37% to 69.59%. The 1% budget remains the common comparison point.

**Table 6. What changes when the review budget grows? Weighted LR on ULB.**

| Budget | Reviews | Frauds found | Normal reviews | Fraud amount (%) | Added fraud / normal |
| --- | --- | --- | --- | --- | --- |
| 0.1% | 57 | 50 | 7 | 57.27 | — |
| 0.5% | 284 | 63 | 221 | 69.37 | +13 / +214 |
| 1% | 568 | 64 | 504 | 69.59 | +1 / +283 |
| 2% | 1135 | 65 | 1070 | 69.69 | +1 / +566 |

Once capacity is set, would accounting for each transaction’s value improve the list? Following Correa Bahnsen et al. [14], we treat the amount of a missed fraud as its potential loss. A constant review cost cancels at fixed capacity, so we compare calibrated risk, amount alone and their product. The original risk shortlist is unchanged by calibration. At 568 reviews it finds 64 frauds and covers 69.59% of fraud amount, compared with 50 and 68.91% for the product. The pattern persists at 284 slots. Amount alone covers 46.56% with three detections at 568. Here, weighting by amount gives up detections without covering more fraud value.

\clearpage

## 4.5 Does looking back improve the list?

Changing the ranking rule on ULB did not improve the queue. Would better information help? ULB cannot link a customer’s payments, while Handbook can. Each method reviews 1,458 of the same 145,739 payments. Table 7 compares transaction features with histories and customer–terminal links.

**Table 7. Handbook formal test, static models and the same 1% budget.**

| Input view | LR AP | LR TP | IF AP | IF TP |
| --- | ---: | ---: | ---: | ---: |
| Current transaction | 0.2692 | 346 | 0.1596 | 334 |
| + Customer history | 0.2233 | 339 | 0.0529 | 222 |
| + Terminal history | 0.2500 | 338 | 0.0205 | 55 |
| + Both histories | 0.2130 | 334 | 0.0294 | 139 |
| Both + relations | 0.2064 | 333 | 0.0229 | 104 |

![Handbook formal test: AP and recall for the same LR and IF settings across feature views. “+Relation” extends the both-history view.](../results/figures/report_context.pdf){width=100%}

The current-transaction LR finds 346 frauds. Adding both histories reduces that to 334, and adding relationships reduces it to 333. An amount-only ranking also finds 346, suggesting a strong amount-driven component in this simulator. The parallel IF comparison shows a larger decline with the tested histories. A supplemental ranking based only on the ratio to a customer’s past mean finds 255 frauds. It identifies 46 frauds outside the amount ranking’s list (Appendix B).

The previous test adds summary statistics. A separate experiment adds a pattern based on the customer's last three payments. With or without their order, the pattern raises both-history LR from 334 to 351 detections. Appendix B reports that comparison and a clustering check on which groups the original list misses.

\clearpage

## 4.6 What if labels arrive late or payment history is missing?

The feedback experiment asks how to spend the review budget when reviewed cases supply future labels [10]. We replay Handbook with 100 daily slots and a two-day label delay. All policies start with the same weighted LR. Two policies reserve 10 of those slots for random or uncertain cases, and updates use reviewed labels.

**Table 8. Supplemental replay on Handbook days 45–59.**

| Feedback policy | Reviews | Frauds found | Ranking-only top 100 |
| --- | --- | --- | --- |
| Static ranking | 1500 | 346 | 346 |
| Risk-only updates | 1500 | 345 | 345 |
| Risk + random | 1500 | 343–344 | 345 |
| Risk + uncertainty | 1500 | 344 | 345 |

The static policy finds 346 frauds, versus 343–345 for the updating policies. Even if all 100 slots were assigned by score after an update, the resulting rankings find 345. This replay gives no evidence of a gain from allocating some reviews to collect different labels. Appendix B details the timing and scoring.

![Handbook formal test under missing event histories. Each condition rebuilds past-only features for the same test transactions and scores the same frozen models. Shading is the range across seeds 42/43/44.](../results/figures/report_stress.pdf){width=100%}

A separate test changes the information used to score each payment. With 30% of past events missing, both-history IF falls from 139 to 77–82 detections. LR finds 334–337. The test payments and review capacity stay fixed. Appendix C reports the pre-test label-delay snapshots and the checks for new customers and terminals.

\clearpage

## 4.7 What does the list miss, and does the choice change?

Apriori helps describe the frauds the review list misses. One ULB rule flags 3,846 payments, including 52 frauds. The 21-rule union covers all 10 frauds that weighted LR misses, but it also flags 56,053 of 56,746 payments. With only 568 slots, its value is in diagnosing the misses.

On Handbook, one rule flags payments of at least 65.22 that are also at least about 1.20 times the customer’s recent average. It includes 514 frauds among 28,997 flagged payments. Table 9 shows where rule coverage and actual reviews differ across known simulator scenarios.

**Table 9. Handbook fraud mechanisms; TP from the global 1% history-model lists.**

| Final scenario | Frauds | History LR TP | History IF TP | Covered by rules |
| --- | ---: | ---: | ---: | ---: |
| 1 | 73 | 70 | 7 | 73 |
| 2 | 800 | 4 | 9 | 650 |
| 3 | 407 | 260 | 123 | 399 |

History LR finds 70/73 frauds in scenario 1, 4/800 in the terminal-compromise scenario and 260/407 in scenario 3. IF finds 7, 9 and 123. These known scenario labels identify misses after scoring. A complementary Gaussian mixture model (GMM) groups similar payments by amount and recent activity. The low-amount group has 141 frauds, but receives only two reviews from the same LR list, both normal (Table B2).

Handbook shows that a useful queue can still overlook whole groups. On PaySim we ask a related question: does the best way to build the queue change in mobile payments? We refit the models in the new setting and give each method the same 1,289 slots on 128,873 test transactions.

**Table 10. PaySim formal test.**

| PaySim method | AP | TP | Precision (%) | Recall (%) |
| --- | ---: | ---: | ---: | ---: |
| Amount | 0.0798 | 94 | 7.29 | 22.76 |
| Weighted LR | 0.0634 | 80 | 6.21 | 19.37 |
| Fixed IF | 0.0447 | 102 | 7.91 | 24.70 |

On PaySim, amount sorting beats weighted LR at 1%, while IF finds eight more frauds than amount sorting and covers 79.02% of fraud amount, versus 77.05%. The EMSS simulator [3] motivates a simple priority rule for transfers and cash withdrawals, with amount sorting within each tier. Amount alone already puts only these two types in the review list, so the rule produces exactly the same list. The highest AP belongs to amount sorting. The best choice at the top of the list is therefore specific to the workload and payment setting.

# 5. Conclusion and limitations

The first decision is how many reviews to fund and what they should achieve. On ULB, the preferred model changes with capacity, and extra reviews quickly yield fewer additional detections. A fixed score cutoff can change workload, and combining LR with IF only adds a detection in a larger union. Class rebalancing leaves the 568-slot choice unchanged. Weighting by expected loss also fails to improve amount coverage at the two tested budgets. The original weighted LR is a reasonable choice at 568 reviews (§§4.1–4.4 and Appendix D).

The second decision is which information can actually improve the queue. ULB’s label and feature checks show that full-ranking AP and fixed-budget counts can move differently. On Handbook, general history summaries reduce detections, while a short pattern from recent payments helps. Relative amounts surface different cases and IF is more sensitive to missing histories. In the feedback replay, earlier updates and exploration give no clear advantage over the static queue (§§4.3, 4.5–4.6 and Appendices B–C).

The third decision is what to do about frauds the queue still misses. ULB groups and Handbook’s terminal-compromise and low-amount cases show why a total count can hide blind spots. Apriori helps describe them, even when its rules flag more transactions than staff can check. PaySim then tests the choice in a different setting. The type rule adds nothing to amount sorting, while IF improves the top-1% queue. A review team can set its capacity, compare simple and learned queues at that capacity, and check what each queue leaves behind (§§4.2, 4.7 and Appendices B–C).

The evidence covers one ULB test period with 74 frauds and two simulations. Costs are assumed, label masks use known class proportions, and the new-entity groups contain no test fraud. A deployment study would need later real transactions, actual review costs and fraud-positive examples from new customers or terminals.

\label{maintextend}

\clearpage

# 6. Disclosures

## External Collaborators

None

## AIGC Use

OpenAI Codex and ChatGPT were used to refactor and check code, generate and improve figures, refine the report’s formatting and wording while preserving its overall structure, add references, and improve the poster layout.

# References

[1] L. Liu. *Credit Card Fraud Detection*, Zenodo, v1, 2022. Archive of the ULB/Worldline dataset. DOI: [10.5281/zenodo.7395559](https://doi.org/10.5281/zenodo.7395559).

[2] Fraud Detection Handbook authors. *Transaction data simulator*, in *Reproducible Machine Learning for Credit Card Fraud Detection—Practical Handbook*. [Online chapter](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).

[3] E. A. Lopez-Rojas, A. Elmir and S. Axelsson. “PaySim: A financial mobile money simulator for fraud detection.” 28th European Modeling and Simulation Symposium, 2016, pp. 249–255. [Proceedings](https://www.msc-les.org/proceedings/emss/emss2016/emss2016_249.html).

[4] E. Lopez-Rojas. *Synthetic Financial Datasets for Fraud Detection*, PaySim1 v2, Kaggle. [Dataset page](https://www.kaggle.com/datasets/ealaxi/paysim1).

[5] Fraud Detection Handbook authors. *Validation strategies*. [Online chapter](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_5_ModelValidationAndSelection/ValidationStrategies.html).

[6] Scikit-learn developers. *IsolationForest API documentation*. [Software documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html).

[7] Scikit-learn developers. *average_precision_score API documentation*. [Software documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

[8] Hong Kong Monetary Authority. *Supervisory Policy Manual CR-S-5: Credit Card Business*, §5.4, 2006. [Fraud control](https://www.hkma.gov.hk/media/eng/img/key-functions/banking-stability/supervisory-policy-manual/CR-S-5.pdf#page=32).

[9] A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi. “Calibrating Probability with Undersampling for Unbalanced Classification.” IEEE SSCI, 2015, pp. 159–166. DOI: 10.1109/SSCI.2015.33. [Source](https://www3.nd.edu/~dial/publications/dalpozzolo2015calibrating.pdf).

[10] F. Carcillo, Y.-A. Le Borgne, O. Caelen and G. Bontempi. “An Assessment of Streaming Active Learning Strategies for Real-Life Credit Card Fraud Detection.” IEEE DSAA, 2017, pp. 631–639. DOI: 10.1109/DSAA.2017.10. [Source](https://doi.org/10.1109/DSAA.2017.10).

[11] A. Chugh, A. Patel, M. Prajapati, A. N. K. Zaman and L. Ferdouse. “Financial Fraud Detection Using PaySim and Machine Learning.” IEEE ICMI, 2025, pp. 1–6. DOI: 10.1109/ICMI65310.2025.11141199. [Source](https://doi.org/10.1109/ICMI65310.2025.11141199).

[12] N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer. “SMOTE: Synthetic Minority Over-sampling Technique.” Journal of Artificial Intelligence Research 16 (2002), pp. 321–357. DOI: 10.1613/jair.953. [Source](https://doi.org/10.1613/jair.953).

[13] B. Baesens, S. Höppner, I. Ortner and T. Verdonck. “robROSE: A robust approach for dealing with imbalanced data in fraud detection.” Statistical Methods & Applications 30 (2021), pp. 841–861. DOI: 10.1007/s10260-021-00573-7. [Source](https://doi.org/10.1007/s10260-021-00573-7).

[14] A. Correa Bahnsen, A. Stojanovic, D. Aouada and B. Ottersten. “Cost Sensitive Credit Card Fraud Detection using Bayes Minimum Risk.” IEEE ICMLA, 2013. DOI: 10.1109/ICMLA.2013.68. [Source](https://doi.org/10.1109/ICMLA.2013.68).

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
| Handbook feature views, delays, missing histories and cold start | `handbook_test.json` |
| Handbook rule coverage and scenario results | `handbook_d_test.json` |
| PaySim rankings and review outcomes | `paysim_test.json` |
| Supplemental feedback, history patterns and review-list overlap | `data/supplement_rebuilt.json` |

The main command writes test tables to `data/reproduction/results/tables/` and records the checks in `data/reproduction/reproduction.json`. For binning candidates, see `results/tables/d_validation/manifest.json` (ULB) and `data/reproduction/development/tables/handbook_d.json` (Handbook).

Rebuild the ULB value ranking and PaySim type-rule comparisons in §§4.4 and 4.7 with `python code/workflows/compare_review_policies.py --output data/review_policy_rebuilt.json`. The script checks the frozen partitions and the original baselines. The published output is results/tables/review_policy_comparison.json.

\clearpage

# Appendix B. Supplemental review-list analyses

The Handbook additions reuse the previously examined time split and are exploratory.

**Review feedback (Table 8).** Start with labeled days 0–29 and review 100 transactions per day from day 30. Exploration assigns ten slots to a random draw or the scores closest to 0.5 outside the first 90. Labels from day $d$ become available on day $d+2$. Refitting every third day uses the initial training rows and only the available reviewed labels. Evaluate on days 45–59. The random-policy range uses three seeds.

**Ordered history.** Encode the last three strictly earlier customer transactions within seven days using the training median amount. The unordered version counts high amounts. The ordered version uses eight binary patterns. Rows with fewer than three eligible events have no pattern indicator. Both use the same model and base features.

**Table B1. Handbook static LR with and without recent amount patterns.**

| History features | Reviews | Frauds found | AP |
| --- | --- | --- | --- |
| Existing histories | 1458 | 334 | 0.2130 |
| Histories + unordered pattern | 1458 | 351 | 0.2268 |
| Histories + ordered pattern | 1458 | 351 | 0.2255 |

**Missed groups.** Fit a three-component Gaussian mixture on training log amounts and 1-day customer and terminal counts after scaling. Assign by highest membership and order components by increasing training mean log amount. All rows share the original 1% review list.

**Table B2. Global list allocation by most probable component.**

| GMM group | Transactions | Frauds | Reviews | Found |
| --- | --- | --- | --- | --- |
| Component 1 | 22516 | 141 | 2 | 0 |
| Component 2 | 53800 | 480 | 465 | 115 |
| Component 3 | 69423 | 659 | 991 | 219 |

**Customer-relative amount.** Divide current amount by the customer’s mean amount over strictly earlier transactions in the last seven days. Put rows without a positive historical mean last and break ties by row ID.

**Table B3. Absolute amount versus customer-relative amount on Handbook.**

| Ranking | Reviews | Frauds found | AP |
| --- | ---: | ---: | ---: |
| Absolute amount | 1458 | 346 | 0.2693 |
| Customer-relative amount | 1458 | 255 | 0.1034 |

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
| Weekly, delay 0 days | 0.2134 | 341 | 26.64 |
| Weekly, delay 1 day | 0.2138 | 339 | 26.48 |
| Weekly, delay 7 days | 0.2156 | 340 | 26.56 |

The rolling snapshots only use labels available at their development cutoff. The initial-training cold-start groups include 26 transactions from new customers and no fraud positives, so they do not support a fraud-detection comparison on new entities.

\clearpage

# Appendix D. ULB oversampling under a fixed review budget

The ULB baseline comparison varies how logistic regression handles class imbalance. This retrospective extension asks whether adding synthetic fraud examples makes better use of the same 568 slots. It reuses the deduplicated chronological 60/20/20 split and preserves the natural class mix in validation and test. The project feature view uses all 30 inputs and regularized LR. The paper-style view uses V1–V28 and log(1 + Amount) with unpenalized LR. Resampling and feature scaling use training data only.

SMOTE interpolates among five minority-class neighbors [12]. The robROSE implementation generates examples from robust estimates of the minority distribution [13]. Both approaches increase the 342 training frauds to 3,420 across seeds 42, 43 and 44. The tenfold setting follows the paper’s simulation experiment. Our credit-card comparison uses chronological holdout, log(1 + Amount) and scikit-learn LR, so the numbers are specific to this protocol. Validation ranks each method family by mean detections at 568, then mean AP.

The unmodified robROSE pipeline failed on both feature views for all three seeds when the default Fast MCD covariance fit returned invalid values. The adapted run retries MCD with deterministic initialization when the original fit is invalid. All six adapted runs completed and retained every original training transaction. The original failures are recorded separately.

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

Reproduction files are available in the literature comparison branch at commit 1f1056f. From that checkout, install the pinned R dependencies and author code listed in report/B_CLASSIFICATION.md. Run code/validation/compare_literature.py with --phase development and then --phase test. The adapted run adds --mcd-repair to both phases. The results/tables/literature_mcd_repaired_comparison.csv file records AP and detections at all four capacities.
