"""Collect all `*_eval_best.json` files and their baselines into one Markdown results table.

uv run python -m lobgen.lobgan.summarize [--out reports/summary.md]
"""

import argparse
import json
import statistics
from pathlib import Path

from lobgen.common import config_sample6m as cfg

RUNS = cfg.OUT_DIR / "lobgan" / "runs"
BASELINES = cfg.OUT_DIR / "lobgan" / "baselines"
BASELINE_NAMES = {"persistence": "Persistence", "var1": "Gaussian VAR(1)", "knn": "k-NN (k=50)"}


def _get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _pct(x):
    return "-" if x is None else f"{100 * x:.2f}%"


def _label(meta: dict) -> str:
    name = meta.get("config_name") or Path(meta["run_dir"]).name
    if not meta.get("config_name"):
        name = "gru" if meta["model_config"]["use_history"] else "markov"
    return f"{name} s{meta['seed']}"


def gan_row(d: dict) -> dict:
    t = d["test"]
    lh = t.get("long_horizon", {})
    h1 = lh.get("1h", {})
    ret = h1.get("horizon_return", {})
    std_ratio = ret["gen_std"] / ret["real_std"] if ret.get("real_std") else None
    return {
        "val": _get(d, "val_checkpoint", "score"),
        "dm": _get(t, "one_step", "marginals", "dm", "ks"),
        "spread": _get(t, "one_step", "marginals", "spread", "ks"),
        "n_trd": _get(t, "one_step", "marginals", "n_trd", "ks"),
        "price": _get(t, "blocks_64s", "realism_table", "price_realism", "ks"),
        "vol": _get(t, "blocks_64s", "realism_table", "volume_realism", "ks"),
        "ret64": _get(t, "blocks_64s", "returns", "ret_32", "ks") or _get(lh, "64s", "horizon_return", "ks"),
        "crps60": _get(t, "forecast", "60s", "crps"),
        "cov60": _get(t, "forecast", "60s", "coverage_80"),
        "proj": _get(t, "book_validity", "rollout_64s_projection_rate"),
        "ret1h": ret.get("ks"),
        "std1h": std_ratio,
        "spdrift1h": _get(h1, "drift", "spread_ratio_gen_end_over_start"),
    }


def baseline_row(m: dict) -> dict:
    return {
        "val": _get(m, "val_checkpoint", "score"),
        "dm": _get(m, "test_one_step", "marginals", "dm", "ks"),
        "spread": _get(m, "test_one_step", "marginals", "spread", "ks"),
        "n_trd": _get(m, "test_one_step", "marginals", "n_trd", "ks"),
        "price": _get(m, "test_64s_blocks", "realism_table", "price_realism", "ks"),
        "vol": _get(m, "test_64s_blocks", "realism_table", "volume_realism", "ks"),
        "ret64": _get(m, "test_64s_blocks", "returns", "ret_32", "ks"),
        "crps60": _get(m, "test_forecast", "60s", "crps"),
        "cov60": _get(m, "test_forecast", "60s", "coverage_80"),
        "proj": _get(m, "test_book_validity", "rollout_projection_rate"),
    }


COLS = [
    ("Val score", "val", _f), ("dm KS", "dm", _f), ("spread KS", "spread", _f), ("n_trd KS", "n_trd", _f),
    ("64s price KS", "price", _f), ("64s vol KS", "vol", _f), ("CRPS 60s", "crps60", _f), ("Cov80 60s", "cov60", _f),
    ("Proj 64s", "proj", _pct), ("1h ret KS", "ret1h", _f), ("1h std gen/real", "std1h", _f),
    ("1h spread drift", "spdrift1h", _f),
]


def table(rows: list[tuple[str, dict]]) -> str:
    head = "| Model | " + " | ".join(c[0] for c in COLS) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in COLS) + " |"
    body = [f"| {name} | " + " | ".join(fmt(r.get(k)) for _, k, fmt in COLS) + " |" for name, r in rows]
    return "\n".join([head, sep, *body])


def mean_std(rows: list[dict]) -> dict:
    out = {}
    for _, k, _ in COLS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)
    return out


def ms_table(groups: list[tuple[str, list[dict]]]) -> str:
    head = "| Variant (n seeds) | " + " | ".join(c[0] for c in COLS) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in COLS) + " |"
    body = []
    for name, rows in groups:
        ms = mean_std(rows)
        cells = []
        for _, k, fmt in COLS:
            if k not in ms:
                cells.append("-")
            elif fmt is _pct:
                cells.append(f"{100 * ms[k][0]:.2f} ± {100 * ms[k][1]:.2f}%")
            else:
                cells.append(f"{ms[k][0]:.3f} ± {ms[k][1]:.3f}")
        body.append(f"| {name} ({len(rows)}) | " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])


def stress_table(evals: list[dict]) -> str:
    head = "| Model | Period | dm KS | P(dm=0) gen (real) | 64s price KS | 64s vol KS | CRPS 60s | Cov80 60s | 30min spread drift |"
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    body = []
    for d in evals:
        for period in ("test", "stress"):
            p = d.get(period)
            if not p:
                continue
            zm = _get(p, "one_step", "zero_move") or {}
            body.append(
                f"| {_label(d['meta'])} | {period} | {_f(_get(p, 'one_step', 'marginals', 'dm', 'ks'))} | "
                f"{_f(zm.get('p_zero_gen'))} ({_f(zm.get('p_zero_real'))}) | "
                f"{_f(_get(p, 'blocks_64s', 'realism_table', 'price_realism', 'ks'))} | "
                f"{_f(_get(p, 'blocks_64s', 'realism_table', 'volume_realism', 'ks'))} | "
                f"{_f(_get(p, 'forecast', '60s', 'crps'))} | {_f(_get(p, 'forecast', '60s', 'coverage_80'))} | "
                f"{_f(_get(p, 'long_horizon', '30min', 'drift', 'spread_ratio_gen_end_over_start'))} |"
            )
    return "\n".join([head, sep, *body])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.REPO_ROOT / "reports" / "summary.md")
    args = ap.parse_args()

    evals = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/*_eval_best.json"))]
    groups: dict[tuple[str, str], list[dict]] = {}
    for d in evals:
        groups.setdefault((d["meta"]["split"], d["meta"]["res"]), []).append(d)

    def baselines(split: str, res: str) -> list[tuple[str, dict]]:
        p = BASELINES / f"split_{split}_{res}.json"
        if not p.is_file():
            return []
        models = json.loads(p.read_text())["models"]
        return [(BASELINE_NAMES.get(k, k), baseline_row(models[k])) for k in BASELINE_NAMES if k in models]

    out = [
        "# LOB GAN results, 6 month Eurex FESX sample",
        "",
        "All numbers on the test days of each split (`best.pt`, selected on validation). KS distances, lower is better. "
        "Cov80 should be 0.80. Drift ratio target 0.8 to 1.25. `std gen/real` should be 1.",
        "",
    ]

    for split, res in sorted(groups, key=lambda sr: (sr[0], -cfg.step_s(sr[1]))):
        runs = sorted(groups[(split, res)], key=lambda d: _label(d["meta"]))
        out += [f"## Split {split}, {res}", "", table(baselines(split, res) + [(_label(d["meta"]), gan_row(d)) for d in runs]), ""]

    seed_groups: dict[str, list[dict]] = {}
    for d in groups.get(("A", "2s"), []):
        m = d["meta"]
        key = m.get("config_name") or ("sample6m_2s" if m["model_config"]["use_history"] else "sample6m_2s_markov")
        seed_groups.setdefault(key, []).append(gan_row(d))
    multi = [(k, v) for k, v in sorted(seed_groups.items()) if len(v) > 1]
    if multi:
        out += ["## Seed mean ± std (Split A, 2s)", "", ms_table(multi), ""]

    b_runs = [d for (s, _), ds in groups.items() if s.startswith("B") for d in ds]
    if b_runs:
        out += ["## Split B walk forward (2s), GAN vs k-NN per fold", "",
                "| Fold | Test month | GAN 64s price KS | k-NN 64s price KS | GAN 64s vol KS | k-NN 64s vol KS | GAN CRPS 60s | k-NN CRPS 60s | GAN 1h spread drift |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for d in sorted(b_runs, key=lambda d: d["meta"]["split"]):
            s = d["meta"]["split"]
            g = gan_row(d)
            k = dict(baselines(s, "2s")).get("k-NN (k=50)", {})
            month = (d["test"].get("days") or ["?"])[0][:7]
            out.append(f"| {s} | {month} | {_f(g['price'])} | {_f(k.get('price'))} | {_f(g['vol'])} | {_f(k.get('vol'))} | "
                       f"{_f(g['crps60'])} | {_f(k.get('crps60'))} | {_f(g['spdrift1h'])} |")
        out.append("")

    stress = [d for d in groups.get(("A", "2s"), []) if d.get("stress")]
    if stress:
        out += ["## April stress (tariff shock) vs June test, Split A 2s", "", stress_table(sorted(stress, key=lambda d: _label(d["meta"]))), ""]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out))
    print(f"wrote {args.out} ({len(evals)} runs)")


if __name__ == "__main__":
    main()
