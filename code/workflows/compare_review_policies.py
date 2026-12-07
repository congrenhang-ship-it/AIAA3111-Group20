"""Evaluate retrospective review policies and budget sensitivity across datasets."""

import argparse
import json
from math import ceil, isclose
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from classification import score_model, train_model
from evaluation import partition_description
from handbook import CONTEXT_COLUMNS, SPLIT_DAYS
from paysim import SEED, _scores as paysim_scores, _view as paysim_view, load_paysim_sample
from preprocessing import data_sha256, get_features, load_data, split_data
from temporal import DAY_SECONDS, handbook_history_builder
from unsupervised import fit_isolation_forest

BUDGETS = (0.005, 0.01, 0.02)


def ranking(rows, scores, priority=None):
    keys = [rows.row_id.to_numpy(), -np.asarray(scores)]
    if priority is not None:
        keys.append(-np.asarray(priority, dtype=np.int8))
    return np.lexsort(keys)


def review_summary(rows, order, budget, *, by_type=False):
    reviewed = rows.iloc[order[:budget]]
    found = reviewed.loc[reviewed.Class.eq(1)]
    total = rows.loc[rows.Class.eq(1), "Amount"].sum()
    covered = found.Amount.sum()
    result = {
        "reviews": len(reviewed),
        "frauds_found": len(found),
        "normal_reviews": len(reviewed) - len(found),
        "frauds_missed": int(rows.Class.sum()) - len(found),
        "fraud_amount_covered": float(covered),
        "fraud_amount_missed": float(total - covered),
        "fraud_amount_coverage": float(covered / total),
    }
    if by_type:
        result["by_type"] = {
            name: {
                "frauds_in_population": int(population.Class.sum()),
                "reviews": int(reviewed.type.eq(name).sum()),
                "frauds_found": int(found.type.eq(name).sum()),
            }
            for name, population in rows.groupby("type", sort=True)
        }
    return result


def verify_baseline(actual, formal, method):
    baseline = next(row for row in formal["metrics"][method]["budgets"] if row["K"] == actual["reviews"])
    if (
        actual["frauds_found"] != baseline["TP"]
        or actual["normal_reviews"] != baseline["FP"]
        or not isclose(actual["fraud_amount_covered"], baseline["fraud_amount_detected"], abs_tol=1e-6)
    ):
        raise ValueError(f"Reproduced baseline differs from the formal report: {method}, K={actual['reviews']}")


def compare_ulb(path, freeze, formal):
    if data_sha256(path) != freeze["sha256"]:
        raise ValueError("ULB data differ from the frozen input")
    train, validation, test = split_data(load_data(path))
    splits = dict(zip(("train", "validation", "test"), map(partition_description, (train, validation, test))))
    if splits != freeze["partitions"]:
        raise ValueError("ULB partitions differ from the project freeze")

    model = train_model(get_features(train), train.Class, "logistic_regression", "class_weight", SEED)
    val_logits = model.decision_function(get_features(validation)).reshape(-1, 1)
    calibration = LogisticRegression().fit(val_logits, validation.Class)
    features = get_features(test)
    test_logits = model.decision_function(features).reshape(-1, 1)
    probability = calibration.predict_proba(test_logits)[:, 1]
    amounts = test.Amount.to_numpy()
    orders = {
        "weighted_lr": ranking(test, score_model(model, features)),
        "calibrated_risk": ranking(test, probability),
        "amount": ranking(test, amounts),
        "estimated_loss_avoided": ranking(test, probability * amounts),
    }
    outcomes = {}
    changes = {}
    for fraction in (0.005, 0.01):
        budget = ceil(fraction * len(test))
        result = {method: review_summary(test, order, budget) for method, order in orders.items()}
        verify_baseline(result["weighted_lr"], formal, "logistic_regression_class_weight")
        reference_set = set(orders["weighted_lr"][:budget])
        if reference_set != set(orders["calibrated_risk"][:budget]):
            raise ValueError("Calibration changed the reference review list")
        outcomes[str(budget)] = result
        value_list = set(orders["estimated_loss_avoided"][:budget])
        changes[str(budget)] = {
            "removed_from_risk": review_summary(test, sorted(reference_set - value_list), len(reference_set - value_list)),
            "added_by_value": review_summary(test, sorted(value_list - reference_set), len(value_list - reference_set)),
        }
    return {
        "partitions": splits,
        "calibration": {
            "method": "Unweighted one-variable logistic regression on the frozen validation logits",
            "slope": float(calibration.coef_[0, 0]),
            "intercept": float(calibration.intercept_[0]),
        },
        "test": outcomes,
        "value_reordering": changes,
    }


def compare_handbook(path, freeze, formal):
    if data_sha256(path) != freeze["data_sha256"]:
        raise ValueError("Handbook data differ from the frozen input")
    rows = pd.read_csv(path, float_precision="round_trip")
    train_end, start, stop = SPLIT_DAYS
    train = rows.loc[rows.Time.lt(train_end * DAY_SECONDS)]
    test = rows.loc[rows.Time.ge(start * DAY_SECONDS) & rows.Time.lt(stop * DAY_SECONDS)]
    if partition_description(test) != freeze["partitions"]["test"]:
        raise ValueError("Handbook test identities differ from the project freeze")

    views = handbook_history_builder(rows[CONTEXT_COLUMNS])
    results = {str(fraction): {} for fraction in BUDGETS}
    for view_name, features in views.items():
        method = "lr_" + view_name
        model = train_model(features.loc[train.row_id], train.Class, "logistic_regression", "class_weight", SEED)
        order = ranking(test, score_model(model, features.loc[test.row_id]))
        for fraction in BUDGETS:
            k = ceil(fraction * len(test))
            summary = review_summary(test, order, k)
            summary["terminal_compromise_found"] = int(test.iloc[order[:k]].TX_FRAUD_SCENARIO.eq(2).sum())
            verify_baseline(summary, formal, method)
            results[str(fraction)][method] = summary

    terminal = next(row for row in formal["E15"]["mechanisms"] if row["scenario"] == 2)
    if results["0.01"]["lr_both_history"]["terminal_compromise_found"] != terminal["models"]["classifier"]["TP"]:
        raise ValueError("Handbook terminal-compromise count differs from the formal report")
    return {"terminal_compromise_frauds": terminal["frauds"], "budget_sweep": results}


def compare_paysim(path, freeze, formal):
    partitions, provenance = load_paysim_sample(path)
    if provenance != freeze:
        raise ValueError("PaySim source, sample or partitions differ from the project freeze")
    train, test = (partitions[name] for name in ("train", "test"))
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[["type"]])
    features = paysim_view(train, encoder)
    bundle = {
        "encoder": encoder,
        "lr": train_model(features, train.Class, "logistic_regression", "class_weight", SEED),
        "if": fit_isolation_forest(features, seed=SEED, n_estimators=100, max_samples=256, contamination="auto"),
    }

    budget = ceil(0.01 * len(test))
    results = {}
    scores_by_method = paysim_scores(test, bundle)
    test_features = paysim_view(test, encoder)
    for method in ("gaussian_nb", "random_forest"):
        model = train_model(features, train.Class, method, "original", SEED)
        scores_by_method[method] = score_model(model, test_features)
    orders = {method: ranking(test, scores) for method, scores in scores_by_method.items()}
    for method, scores in scores_by_method.items():
        results[method] = review_summary(test, orders[method], budget, by_type=True)
        results[method]["AP"] = float(average_precision_score(test.Class, scores))
        if method in formal["metrics"]:
            verify_baseline(results[method], formal, method)
    priority_types = ("TRANSFER", "CASH_OUT")
    priority = test.type.isin(priority_types)
    order = ranking(test, test.Amount.to_numpy(), priority)
    results["type_then_amount"] = review_summary(test, order, budget, by_type=True)
    amount_order = orders["amount"]
    sweep = {}
    for fraction in BUDGETS:
        k = ceil(fraction * len(test))
        sweep[str(fraction)] = {}
        for method in ("weighted_lr", "amount", "random_forest", "fixed_if"):
            summary = review_summary(test, orders[method], k)
            if method in formal["metrics"]:
                verify_baseline(summary, formal, method)
            sweep[str(fraction)][method] = summary
    wide_budget = sweep["0.02"]["random_forest"]["reviews"]
    forest_order = orders["random_forest"]
    forest_scores = scores_by_method["random_forest"]
    extra_rows = forest_order[budget:wide_budget]
    forest_extension = {
        "score_at_1pct": float(forest_scores[forest_order[budget - 1]]),
        "score_at_2pct": float(forest_scores[forest_order[wide_budget - 1]]),
        "additional_reviews": len(extra_rows),
        "additional_frauds_found": int(test.iloc[extra_rows].Class.sum()),
        "distinct_scores_in_additional_reviews": len(np.unique(forest_scores[extra_rows])),
    }
    return {
        "partitions": provenance["partitions"],
        "random_forest_1pct_to_2pct": forest_extension,
        "priority_types": priority_types,
        "same_review_list_as_amount": bool(np.array_equal(order[:budget], amount_order[:budget])),
        "test": results,
        "budget_sweep": sweep,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = ROOT / "results" / "tables"
    freeze_path = tables / "group_freeze.json"
    freeze = json.loads(freeze_path.read_text())["data"]
    ulb_formal = json.loads((tables / "ulb_test.json").read_text())
    paysim_formal = json.loads((tables / "paysim_test.json").read_text())
    handbook_formal = json.loads((tables / "handbook_test.json").read_text())
    if args.output.exists():
        parser.error("Use a new output path")
    print("Comparing ULB queues", flush=True)
    with threadpool_limits(limits=1):
        ulb = compare_ulb(args.data_dir / "creditcard.csv", freeze["ulb"], ulb_formal)
        print("Comparing Handbook queues", flush=True)
        handbook = compare_handbook(
            args.data_dir / "handbook/v1/transactions.csv", freeze["handbook"], handbook_formal
        )
        print("Comparing PaySim queues", flush=True)
        paysim = compare_paysim(args.data_dir / "paysim_v2.zip", freeze["paysim"], paysim_formal)
    report = {
        "phase": "retrospective_test",
        "freeze_sha256": data_sha256(freeze_path),
        "tie_break": "Stable row ID ascending after score and any priority tier",
        "ulb": ulb,
        "paysim": paysim,
        "handbook": handbook,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
