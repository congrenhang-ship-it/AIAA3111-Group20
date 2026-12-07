"""Post-publication ULB method reproduction: authors' robROSE and SMOTE.

Same shared split and evaluator. Development and retrospective test are separate
commands; the original test has already been observed, so no fresh-holdout claim.
No changes to group_freeze.json or previously published test results.
"""
import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from preprocessing import load_data, split_data, get_features, data_sha256, source_commit, ULB_SHA256
from evaluation import evaluate_scores, partition_description
from classification import train_model, score_model

SEEDS = (42, 43, 44)
AUTHOR_COMMIT = "7b72479dae2ceae5f96dc52e3da66e25807d5607"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def view(data, track):
    if track == "matched30":
        return get_features(data)
    x = data[[f"V{i}" for i in range(1, 29)] + ["Amount"]].copy()
    x["Amount"] = np.log1p(x.Amount)
    return x


def assess(data, scores):
    result = evaluate_scores(data.Class, scores, row_ids=data.row_id)
    result.pop("pr_curve", None)
    return result


def predicted(bundle, data):
    if "pipeline" in bundle:
        return score_model(bundle["pipeline"], get_features(data))
    x = bundle["scaler"].transform(view(data, bundle["track"]))
    positive = list(bundle["classifier"].classes_).index(1)
    return bundle["classifier"].predict_proba(x)[:, positive]


def specifications(mcd_repair=False):
    specs = [{"track": "matched30", "family": family, "seed": 42}
             for family in ["project_lr", "project_weighted_lr", "project_rf"]]
    specs += [{"track": "paper29", "family": "unpenalized_lr", "seed": 42}]
    specs += [{"track": track, "family": family, "seed": seed}
              for track in ["matched30", "paper29"]
              for family in ["smote_lr", "robrose_detmcd_lr" if mcd_repair else "author_robrose_lr"] for seed in SEEDS]
    for spec in specs:
        spec["name"] = f"{spec['track']}_{spec['family']}_seed{spec['seed']}"
    return specs


def protocol(mcd_repair=False):
    result = {
        "paper": "Baesens et al. (2021), robROSE, Statistical Methods & Applications",
        "doi": "10.1007/s10260-021-00573-7",
        "author_source": "https://github.com/SebastiaanHoppner/robROSE",
        "author_commit": AUTHOR_COMMIT,
        "scope": "method-level reproduction under our chronological protocol, not replication of paper Table 11",
        "test_previously_observed": True,
        "tracks": {"matched30": "same 30 inputs and regularized LR as project; isolates oversampling",
                   "paper29": "V1-V28 plus log1p(Amount), training scaling, unpenalized LR"},
        "declared_adaptations": [
            "Original random repeated 2-fold CV replaced by shared deduplicated chronological 60/20/20",
            "Paper says log Amount but handling zeros is unspecified; declare log1p, no test-driven choice",
            "10x minority size follows paper simulation section 5.1.2; credit experiment does not state a separate rate",
            "SMOTE implemented by imbalanced-learn; R glm replaced by unpenalized sklearn LR in paper29",
            "Use common noninterpolated AP instead of presuming identical AUPRC integration",
            "Seeds 42/43/44 declared here; authors R implementation used unchanged with alpha=.5,const=1,dup_size=9",
        ],
        "validation_only_selection": "family mean TP@1%; mean AP; lexical name; seed42 is deployment replicate, not best seed",
        "budgets": [.001, .005, .01, .02], "specifications": specifications(mcd_repair),
    }
    if mcd_repair:
        result["mcd_repair"] = {
            "label": "robROSE with deterministic-MCD fallback; adapted method, not unmodified author run",
            "trigger": "Fast MCD errors or invalid/nonfinite distances, center, or non-positive-definite covariance",
            "fallback": "robustbase::covMcd(nsamp='deterministic'), same alpha=.5; reset sampling RNG to pre-Fast-MCD state",
            "no_changes": "No jitter, feature removal, alpha search, covariance ridge, seed selection, or test-based repair tuning",
            "diagnosis": "Full minority matrix has rank 30/29; Fast MCD returned on.hyperplane count=0 and NaN estimates",
            "reference": "https://cran.r-project.org/web/packages/robustbase/refman/robustbase.html#covMcd",
        }
        result["declared_adaptations"][-1] = "Seeds 42/43/44 fixed; author function with scoped covMcd adapter; alpha=.5,const=1,dup_size=9 unchanged"
    return result


def summarize(prefix="literature"):
    """Publish all fixed conditions, including failures; seed ranges are not CIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    all_rows=[]
    for phase,filename in [("validation",f"{prefix}_development.json"),
                           ("retrospective_test",f"{prefix}_test_extension.json")]:
        data=json.loads((ROOT/"results/tables"/filename).read_text())
        for row in data["results"]:
            if row["status"]!="ok":
                all_rows.append({"phase":phase,**{k:row[k] for k in ["track","family","seed","status"]}})
                continue
            for b in row["metrics"]["budgets"]:
                all_rows.append({"phase":phase,**{k:row[k] for k in ["track","family","seed","status"]},
                                 "AP":row["metrics"]["AP"],**b})
    frame=pd.DataFrame(all_rows)
    frame.to_csv(ROOT/f"results/tables/{prefix}_comparison.csv",index=False)
    figure,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    labels={"project_lr":"Original LR","project_weighted_lr":"Weighted LR",
            "project_rf":"Random forest","unpenalized_lr":"Unpenalized LR",
            "smote_lr":"SMOTE + LR", "robrose_detmcd_lr":"robROSE (MCD repair) + LR"}
    for i,track in enumerate(["matched30","paper29"]):
        selected=frame[(frame.phase=="retrospective_test") & (frame.track==track) &
                       (frame.status=="ok") & (frame.review_fraction==.01)]
        order=[x for x in labels if x in set(selected.family)]
        for j,metric in enumerate(["AP","TP"]):
            groups=[selected[selected.family==name][metric] for name in order]
            means=np.array([g.mean() for g in groups]);low=np.array([g.min() for g in groups]);high=np.array([g.max() for g in groups])
            ax=axes[i,j]
            ax.bar(range(len(order)),means,color="#236b8e")
            ax.errorbar(range(len(order)),means,yerr=np.array([means-low,high-means]),fmt="none",ecolor="black",capsize=5)
            ax.set_xticks(range(len(order)),[labels[n] for n in order],rotation=15,ha="right")
            ax.set_title(("Matched 30 features" if i==0 else "Paper-like 29 features")+" — "+metric)
            ax.set_ylabel("AP" if metric=="AP" else "Mean frauds in 568 reviews")
            ax.set_ylim(0,1 if metric=="AP" else 74)
            for k,m in enumerate(means):ax.text(k,m+(.012 if metric=="AP" else 1),f"{m:.4f}" if metric=="AP" else f"{m:.1f}",ha="center",fontsize=9)
    note = ("Adapted deterministic-MCD fallback; original author failures retained separately."
            if "robrose_detmcd_lr" in set(frame.family) else
            "Author robROSE failed on all six configurations; no scores imputed.")
    figure.suptitle("ULB retrospective literature-method comparison\nBars: mean; whiskers: three-seed range where applicable (not confidence intervals).\n"+note,fontsize=12)
    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / f"{prefix}_comparison.png", dpi=180)
    plt.close(figure)


def run(args):
    prefix = "literature_mcd_repaired" if args.mcd_repair else "literature"
    declared_protocol = protocol(args.mcd_repair)
    raw_hash = data_sha256(args.data)
    if raw_hash != ULB_SHA256:
        raise ValueError("Raw ULB checksum mismatch")
    train, validation, test = split_data(load_data(args.data))
    partitions = {name: partition_description(frame) for name, frame in
                  [("train", train), ("validation", validation), ("test", test)]}
    expected = json.loads((ROOT/"results/tables/d_freeze.json").read_text())["partitions"]
    for name, summary in partitions.items():
        if summary["row_ids_sha256"] != expected[name]["row_ids_sha256"]:
            raise ValueError("Shared ordered row identity mismatch")
    original_freeze_hash = file_hash(ROOT/"results/tables/group_freeze.json")
    output = args.output.resolve()
    source = args.author_source.resolve()
    provenance = {"python": platform.python_version(), "data_sha256": raw_hash,
                  "source_commit": source_commit(ROOT),
                  "runner_sha256": file_hash(Path(__file__)),
                  "bridge_sha256": file_hash(ROOT/"code/validation/reproduce_robrose.R"),
                  "adapter_sha256": file_hash(ROOT/"code/validation/robrose_mcd_adapter.R") if args.mcd_repair else None,
                  "author_source_sha256": file_hash(source/"robROSE/R/robROSE.R"),
                  "versions": {p: importlib.metadata.version(p) for p in
                               ["numpy", "pandas", "scikit-learn", "imbalanced-learn"]},
                  "command": [sys.executable, *sys.argv]}
    if args.phase == "development":
        if output.exists() and not args.resume:
            raise ValueError("Choose a new output directory to preserve evidence")
        if args.resume and ((output/"development.json").exists() or
                json.loads((output/"protocol.json").read_text()) != declared_protocol):
            raise ValueError("Resume only interrupted runs with the identical protocol")
        output.mkdir(parents=True, exist_ok=True)
        author_commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if author_commit != AUTHOR_COMMIT:
            raise ValueError("Unexpected author source revision")
        write(output/"protocol.json", declared_protocol)
        write(ROOT/f"results/tables/{prefix}_protocol.json", declared_protocol)
        scalers, matrices = {}, {}
        for track in ["matched30", "paper29"]:
            x = view(train, track)
            scalers[track] = StandardScaler().fit(x)
            matrices[track] = scalers[track].transform(x)
            pd.DataFrame(matrices[track], columns=x.columns).assign(Class=train.Class.to_numpy()).to_csv(
                output/f"{track}_training.csv", index=False)
        rows = []
        for spec in specifications(args.mcd_repair):
            print("Fitting", spec["name"], flush=True)
            start = time.perf_counter()
            track, family, seed = spec["track"], spec["family"], spec["seed"]
            bundle = {"track": track}
            metadata = {}
            cached = output/(spec["name"]+".joblib")
            if args.resume and cached.exists():
                bundle=joblib.load(cached)
                with threadpool_limits(limits=1):
                    scores=predicted(bundle,validation)
                saved=np.load(output/(spec["name"]+"_validation.npz"))
                np.testing.assert_array_equal(saved["row_id"],validation.row_id)
                np.testing.assert_allclose(scores,saved["score"],rtol=1e-12,atol=1e-12)
                rows.append({**spec,"status":"ok","fit_seconds":None,
                             "sampling":{"reused_from_interrupted_same_protocol_run":True},
                             "model_sha256":file_hash(cached),"metrics":assess(validation,scores)})
                continue
            with threadpool_limits(limits=1), warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                if family.startswith("project_"):
                    model_name = "random_forest" if family == "project_rf" else "logistic_regression"
                    strategy = "class_weight" if family == "project_weighted_lr" else "original"
                    bundle["pipeline"] = train_model(get_features(train), train.Class, model_name, strategy, 42)
                else:
                    x, y = matrices[track], train.Class.to_numpy()
                    if family == "smote_lr":
                        x, y = SMOTE(sampling_strategy={1: int((y==1).sum())*10},
                                     random_state=seed, k_neighbors=5).fit_resample(x, y)
                    elif family in ["author_robrose_lr", "robrose_detmcd_lr"]:
                        synthetic = output/(spec["name"]+"_synthetic.csv")
                        audit = output/(spec["name"]+"_R.csv")
                        completed=subprocess.run([str(args.rscript.resolve()), "--vanilla",
                            str(ROOT/"code/validation/reproduce_robrose.R"), str(output/f"{track}_training.csv"),
                            str(source/"robROSE/R/robROSE.R"), str(synthetic), str(seed), str(audit),
                            "deterministic-fallback" if args.mcd_repair else "author"],
                            cwd=ROOT, capture_output=True, text=True, errors="replace")
                        (output/(spec["name"]+"_R.log")).write_text(completed.stdout+completed.stderr,encoding="utf-8")
                        if completed.returncode:
                            rows.append({**spec,"status":"failed", "stage":"adapted_sampler" if args.mcd_repair else "unmodified_author_sampler",
                                         "error":completed.stderr[-2500:]})
                            write(output/"partial_results.json",rows)
                            print("Author sampler failed; recorded",spec["name"],flush=True)
                            continue
                        generated = pd.read_csv(synthetic)
                        if len(generated) != 9 * int((y == 1).sum()):
                            raise ValueError("Unexpected synthetic row count")
                        names = list(view(train, track).columns)
                        values = generated[names].to_numpy()
                        if not np.isfinite(values).all() or not generated.Class.eq(1).all():
                            raise ValueError("Invalid synthetic minority output")
                        x, y = np.concatenate([x, values]), np.concatenate([y, generated.Class.to_numpy()])
                        metadata = pd.read_csv(audit, keep_default_na=False).iloc[0].to_dict()
                    metadata["fit_rows"] = len(y)
                    metadata["fit_frauds"] = int((y==1).sum())
                    classifier = LogisticRegression(C=1. if track=="matched30" else np.inf,
                        max_iter=3000 if track=="paper29" else 1000,
                        tol=1e-8 if track=="paper29" else 1e-4, random_state=42).fit(x,y)
                    bundle.update(scaler=scalers[track], classifier=classifier)
                scores = predicted(bundle, validation)
            joblib.dump(bundle, output/(spec["name"]+".joblib"))
            np.savez_compressed(output/(spec["name"]+"_validation.npz"), row_id=validation.row_id,
                                Class=validation.Class, score=scores)
            rows.append({**spec, "status":"ok", "model_sha256":file_hash(output/(spec["name"]+".joblib")),
                         "fit_seconds": time.perf_counter()-start,
                         "sampling": metadata, "metrics": assess(validation, scores)})
            write(output/"partial_results.json",rows)
        families = {}
        for track in ["matched30", "paper29"]:
            means = []
            for family in sorted({s["family"] for s in rows if s["track"]==track}):
                group=[s for s in rows if s["track"]==track and s["family"]==family]
                if any(s["status"]!="ok" for s in group):
                    continue
                tp=[next(b["TP"] for b in s["metrics"]["budgets"] if b["review_fraction"]==.01) for s in group]
                means.append({"family":family,"mean_TP":float(np.mean(tp)),
                              "mean_AP":float(np.mean([s["metrics"]["AP"] for s in group]))})
            families[track] = min(means,key=lambda s:(-s["mean_TP"],-s["mean_AP"],s["family"]))
        summary={"phase":"development", "protocol":declared_protocol, "partitions":partitions,
                 "provenance":provenance,"results":rows,"selected_families":families,
                 "original_freeze_sha256":original_freeze_hash}
        write(output/"development.json",summary)
        write(ROOT/f"results/tables/{prefix}_development.json",summary)
    else:
        development=json.loads((output/"development.json").read_text())
        if development["protocol"] != declared_protocol:
            raise ValueError("Development protocol differs from requested test protocol")
        if development["original_freeze_sha256"] != original_freeze_hash:
            raise ValueError("Original freeze changed")
        rows=[]
        for record in development["results"]:
            spec={k:record[k] for k in ["name","track","family","seed"]}
            if record["status"]!="ok":
                rows.append({**spec,"status":"not_evaluated_training_failed"})
                continue
            if file_hash(output/(spec["name"]+".joblib"))!=record["model_sha256"]:
                raise ValueError("Frozen model file changed")
            bundle=joblib.load(output/(spec["name"]+".joblib"))
            with threadpool_limits(limits=1):
                scores=predicted(bundle,test)
            np.savez_compressed(output/(spec["name"]+"_retrospective_test.npz"),row_id=test.row_id,
                                Class=test.Class,score=scores)
            rows.append({**spec,"status":"ok","metrics":assess(test,scores)})
        summary={"phase":"retrospective_test_extension","fresh_holdout":False,
                 "note":"Original test was examined before this protocol; no new confirmatory claim.",
                 "protocol":development["protocol"],"selected_families":development["selected_families"],
                 "partitions":partitions,"provenance":provenance,"results":rows,
                 "development_sha256":file_hash(output/"development.json"),
                 "original_freeze_sha256":original_freeze_hash}
        write(ROOT/f"results/tables/{prefix}_test_extension.json",summary)
        summarize(prefix)
    if file_hash(ROOT/"results/tables/group_freeze.json")!=original_freeze_hash:
        raise AssertionError("Original freeze was modified")
    print(json.dumps(summary["selected_families"],indent=2),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["development","test"],required=True)
    p.add_argument("--data",type=Path,default=ROOT/"data/creditcard.csv")
    p.add_argument("--output",type=Path,default=ROOT/"data/literature_reproduction_20261207")
    p.add_argument("--author-source",type=Path,default=ROOT/"data/literature_source/robROSE")
    p.add_argument("--rscript",type=Path,default=ROOT/"data/r_runtime/bin/Rscript.exe")
    p.add_argument("--resume",action="store_true",help="Reuse verified artifacts from an interrupted identical protocol only")
    p.add_argument("--mcd-repair",action="store_true",help="Explicitly adapt robROSE with a validated deterministic-MCD fallback; separate public results")
    args = p.parse_args()
    if args.mcd_repair and args.output == ROOT/"data/literature_reproduction_20261207":
        args.output = ROOT/"data/literature_mcd_repaired_20261207"
    run(args)
