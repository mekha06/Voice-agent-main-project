"""Generate review files and score either synthetic or paired CSV inputs."""
import argparse
import csv
import json
from pathlib import Path
from .linguistic import Rules, evaluate


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--dataset", choices=["custom", "openslr_63"])
    args = parser.parse_args()
    rules = Rules()
    out = Path("reports/normalization")
    out.mkdir(parents=True, exist_ok=True)
    write(out/"rule_review.csv", [
        dict(rule_id=k, category=g, variant=x, canonical=y,
             active=x in rules.active) for k,(g,x,y) in rules.catalog.items()])
    if any(vars(args).values()):
        if not all(vars(args).values()):
            parser.error("Supply all three arguments together.")
        name = args.dataset
        refs, preds = read(args.references), read(args.predictions)
    else:
        name = "synthetic"
        pairs = [("appointment","അപ്പോയിന്റ്മെന്റ്"),("നാളെ പത്ത് മണിക്ക്","നാളെ 10 മണിക്ക്"),
                 ("൧൦","10"),("10","11"),("വേണം","വേണ്ട"),("കിട്ടോ","കിട്ടുമോ"),
                 (".5","5"),("0012","12"),("10 am","10 pm"),("5 mg","50 mg")]
        refs = [dict(audio_id=str(i), transcript=a) for i,(a,b) in enumerate(pairs)]
        preds = [dict(audio_id=str(i), prediction=b) for i,(a,b) in enumerate(pairs)]
    if not refs:
        parser.error("No reference rows")
    report = evaluate(refs, preds, dataset_name=name, rules=rules)
    (out/f"{name}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    write(out/f"{name}_comparison.csv", [
        dict(audio_id=c["audio_id"], **{f"{mode}_{k}":m["rate"]
             for mode,metrics in c["metrics"].items() for k,m in metrics.items()})
        for c in report["per_clip"]])
    print(name, len(refs), "pairs,", len(rules.active), "active dictionary rules.", out)


if __name__ == "__main__":
    main()
