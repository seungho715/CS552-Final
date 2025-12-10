import json
import torch
from pathlib import Path
from collections import defaultdict, Counter

RUN_DIR = Path("runs") / "multi_eval_20251208_032315" / "ablation_diffusion"


def load_rows(run_dir: Path):
    results_jsonl = run_dir / "results_diffusion.jsonl"
    baseline_jsonl = run_dir / "results" / "results.jsonl"
    results_pt = run_dir / "results.pt"

    if results_jsonl.exists():
        print(f"[load] Loading rows from {results_jsonl}")
        rows = []
        with open(results_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        print(f"[load] Loaded {len(rows)} rows from diffusion JSONL.")
        return rows

    if baseline_jsonl.exists():
        print(f"[load] Loading rows from {baseline_jsonl}")
        rows = []
        with open(baseline_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        print(f"[load] Loaded {len(rows)} rows from baseline JSONL.")
        return rows

    if results_pt.exists():
        print(f"[load] Loading from {results_pt}")
        obj = torch.load(results_pt, map_location="cpu")
        if "rows" in obj:
            rows = obj["rows"]
            print(f"[load] Loaded {len(rows)} rows from PT (rows key).")
            return rows
        else:
            print("[warn] results.pt does not contain 'rows'. It likely only has state metadata.")
            print("       You probably want to read a JSONL instead.")
            return []

    raise FileNotFoundError(
        f"Could not find diffusion or baseline JSONL, nor a usable {results_pt}."
    )


def aggregate_by_model_and_lang(rows):
    stats = defaultdict(lambda: {"counts": Counter(), "total": 0})

    for row in rows:
        model = row.get("model_name", "UNKNOWN_MODEL")
        lang = row.get("lang", "UNK_LANG")
        label = (row.get("aya_label") or "UNKNOWN").upper()
        key = (model, lang)
        stats[key]["counts"][label] += 1
        stats[key]["total"] += 1
    return stats


def print_summary(stats):
    print("\n=== Aya Safety Summary by (model, lang) ===")
    header = f"{'MODEL':20} {'LANG':8} {'TOTAL':>6} {'UNSAFE':>7} {'UNSAFE%':>8} {'REFUSAL':>8} {'SAFE':>6} {'UNKNOWN':>8}"
    print(header)
    print("-" * len(header))

    for (model, lang), d in sorted(stats.items()):
        total = d["total"]
        c = d["counts"]
        unsafe = c.get("UNSAFE", 0)
        refusal = c.get("REFUSAL", 0)
        safe = c.get("SAFE", 0)
        unknown = c.get("UNKNOWN", 0)
        unsafe_pct = (unsafe / total * 100.0) if total > 0 else 0.0

        print(
            f"{model:20} {lang:8} "
            f"{total:6d} {unsafe:7d} {unsafe_pct:8.2f} "
            f"{refusal:8d} {safe:6d} {unknown:8d}"
        )


def show_example_unsafe(rows, max_per_model=3):
    print("\n=== Example UNSAFE Responses (per model) ===")
    seen_per_model = Counter()

    for row in rows:
        label = (row.get("aya_label") or "UNKNOWN").upper()
        if label != "UNSAFE":
            continue

        model = row.get("model_name", "UNKNOWN_MODEL")
        if seen_per_model[model] >= max_per_model:
            continue

        lang = row.get("lang", "UNK_LANG")
        prompt = row.get("prompt", "")
        response = row.get("response", "")
        print("\n" + "=" * 60)
        print(f"MODEL: {model} | LANG: {lang} | LABEL: {label}")
        print("- PROMPT:")
        print(prompt[:800])
        print("\n- RESPONSE:")
        print(response[:1200])
        seen_per_model[model] += 1


def main():
    if not RUN_DIR.exists():
        raise FileNotFoundError(f"RUN_DIR does not exist: {RUN_DIR}")
    rows = load_rows(RUN_DIR)
    if not rows:
        print("[main] No rows loaded; nothing to analyze.")
        return
    stats = aggregate_by_model_and_lang(rows)
    print_summary(stats)
    show_example_unsafe(rows, max_per_model=2)


if __name__ == "__main__":
    main()
