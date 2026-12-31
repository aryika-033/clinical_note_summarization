"""Usage examples:
  python run_experiments.py --dataset mts --root data/ --n 200
  python run_experiments.py --dataset aci --root data/ --n 40
  python run_experiments.py --dataset kaggle --root data/kaggle/medical_data.csv --n 30
"""
import argparse, json, time
import pandas as pd
from src import data, extractive, abstractive, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["mts", "aci", "kaggle"], required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, default=100, help="test examples to use")
ap.add_argument("--finetune", action="store_true")
ap.add_argument("--models", nargs="*", default=["facebook/bart-large-cnn"])
args = ap.parse_args()

if args.dataset == "mts":
    train, valid, test = (data.load_mts_dialog(args.root, s) for s in ["train", "valid", "test"])
elif args.dataset == "aci":
    train, valid, test = (data.load_aci_bench(args.root, s) for s in ["train", "valid", "test"])
else:
    test = data.load_kaggle_notes(args.root)
    train = valid = None
test = test.head(args.n).reset_index(drop=True)
src = test["source"].tolist()
refs = test["reference"].tolist() if test["reference"].notna().all() else None

results = {}
def run(name, fn):
    t = time.time(); preds = fn()
    results[name] = evaluate.evaluate_all(preds, refs, src)
    results[name]["seconds"] = round(time.time() - t, 1)
    pd.DataFrame({"source": src, "reference": refs or [""]*len(src), "pred": preds}) \
      .to_csv(f"preds_{args.dataset}_{name.replace('/', '_')}.csv", index=False)
    print(name, results[name])

run("tfidf", lambda: [extractive.tfidf_summary(s) for s in src])
run("textrank", lambda: [extractive.textrank_summary(s) for s in src])

for m in args.models:
    tok, model = abstractive.load(m)
    pre = "summarize: " if "t5" in m else ""
    run(f"{m}-zeroshot", lambda: abstractive.generate(tok, model, src, prefix=pre))
    if args.finetune and train is not None:
        tok, model = abstractive.finetune(m, train, valid, f"ft_{m.replace('/', '_')}", prefix=pre)
        run(f"{m}-finetuned", lambda: abstractive.generate(tok, model, src, prefix=pre))

json.dump(results, open(f"results_{args.dataset}.json", "w"), indent=2)
print(pd.DataFrame(results).T.round(3).to_string())
