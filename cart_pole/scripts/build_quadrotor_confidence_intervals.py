#!/usr/bin/env python3
"""Export episode-based 95% intervals for quadrotor Tables 3(a) and 4(a).

Read saved counts and audited episode pairs. No training or rollouts occur.
The existing manuscript, tables and figures are left as provided.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from build_tables_and_figures import TABLE_CAPTIONS, tex_escape


QUADROTOR = Path("/mnt/c/Users/tmavarva/Documents/Thesis/LNN_behavioural_cloning_quadrotor")
MODELS = ("MLP", "RNN", "CT-RNN", "CfC", "LTC", "GRU", "LSTM")
ARCHITECTURES = dict(zip(MODELS, ("mlp", "rnn", "ct_rnn", "cfc", "recurrent_ppo_ltc", "gru", "lstm")))
METHOD_URL = "https://www.statsmodels.org/dev/generated/statsmodels.stats.proportion.confint_proportions_paired.html"
REFERENCE_URL = "https://github.com/statsmodels/statsmodels/blob/main/statsmodels/stats/tests/test_proportion.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(successes, total):
    """Wilson score bounds in percentage units, including 0/n and n/n."""
    interval = binomtest(int(successes), int(total)).proportion_ci(
        confidence_level=.95, method="wilson")
    return 100 * interval.low, 100 * interval.high


def paired_newcombe(counts):
    """Newcombe method 10 for treated minus nominal, in percentage points.

    Table orientation: [[both succeed, treated only], [nominal only, both fail]].
    Uses marginal Wilson limits and the corrected phi coefficient described at
    METHOD_URL; unlike unpaired intervals, this uses the observed pairing.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (2, 2) or (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("paired counts must be a nonnegative integer 2x2 table")
    total = counts.sum()
    if total <= 0:
        raise ValueError("empty paired sample")
    rows, columns = counts.sum(axis=1), counts.sum(axis=0)
    p, q = rows[0] / total, columns[0] / total
    lp, up = np.array(wilson(rows[0], total)) / 100
    lq, uq = np.array(wilson(columns[0], total)) / 100
    product = np.prod(rows) * np.prod(columns)
    correlation = 0.
    if product:
        determinant = counts[0, 0] * counts[1, 1] - counts[0, 1] * counts[1, 0]
        corrected = max(0., determinant - total / 2) if determinant >= 0 else determinant
        correlation = corrected / np.sqrt(product)
    delta = p - q
    lower_width = np.sqrt(max(0., (p - lp) ** 2 + (uq - q) ** 2
                             - 2 * correlation * (p - lp) * (uq - q)))
    upper_width = np.sqrt(max(0., (up - p) ** 2 + (q - lq) ** 2
                             - 2 * correlation * (up - p) * (q - lq)))
    return 100 * max(-1., delta - lower_width), 100 * min(1., delta + upper_width)


def check_reference_values():
    # Independent numerical fixtures published in statsmodels' paired-CI tests
    # and cross-checked there against the R package ratesci (see REFERENCE_URL).
    examples = [
        ((10, 5, 2, 20), (-.0643926051, .2211160179)),
        ((3, 12, 7, 3), (-.1336023844, .4874632352)),
        ((10, 0, 0, 20), (-.0722182713, .0722182713)),
        ((0, 5, 3, 0), (-.3885152108, .7263114284)),
        ((0, 0, 4, 6), (-.6873262303, -.0383858209)),
        ((5, 3, 0, 2), (-.0529530013, .5665478379)),
        ((1, 1, 1, 1), (-.4949196078, .4949196078)),
        ((100, 20, 30, 850), (-.0243592378, .0041365528)),
        ((2, 0, 0, 0), (-.6576197725, .6576197725)),
        ((0, 3, 0, 0), (.2059232825, 1.)),
    ]
    for flat, expected in examples:
        counts = np.array(flat).reshape(2, 2)
        np.testing.assert_allclose(np.array(paired_newcombe(counts)) / 100, expected, atol=1e-9, rtol=0)
        opposite = paired_newcombe(counts.T)
        np.testing.assert_allclose(opposite, -np.array(paired_newcombe(counts))[::-1], atol=1e-10)
    return len(examples)


class Inputs:
    def __init__(self, root, quadrotor):
        self.root, self.quadrotor = root, quadrotor
        self.sources, self.cache = {}, {}
        self.document = root / "report/tables_and_figures"
        self.document_audit = self.json(self.document / "manifest.json")
        self.rl_audit = self.json(root / "report/quadrotor_rl/source_audit.json")
        self.bc_audit = self.json(quadrotor / "results/paper_bc/tables/manifest.json")

    def record(self, path, expected=None):
        actual = digest(path)
        if isinstance(expected, dict):
            expected = expected["sha256"]
        if expected is not None and actual != expected:
            raise ValueError(f"saved input differs from its audit: {path}")
        self.sources[str(path)] = actual

    def json(self, path, expected=None):
        self.record(path, expected)
        return json.loads(path.read_text())

    def frame(self, name, header="infer"):
        relative = "data/" + name + ".csv"
        path = self.document / relative
        self.record(path, self.document_audit["output_sha256"][relative])
        return pd.read_csv(path, header=header, dtype=str if header is None else None).fillna("")

    def episodes(self, source, paradigm, model):
        key = (source, paradigm, model)
        if key in self.cache:
            return self.cache[key]
        audit = self.bc_audit["source_files"] if paradigm == "BC" else self.rl_audit["source_sha256"]
        values = {}
        for name in ("episodes.csv", "metadata.json"):
            relative = source + "/" + name
            if relative not in audit:
                raise ValueError(f"episode input is absent from its audit: {relative}")
            path = self.quadrotor / relative
            self.record(path, audit[relative])
            values[name] = pd.read_csv(path) if name.endswith("csv") else json.loads(path.read_text())
        frame, meta = values["episodes.csv"], values["metadata.json"]
        if meta["architecture"] != ARCHITECTURES[model]:
            raise ValueError(f"recorded architecture differs from table: {source}")
        success = "success" if paradigm == "BC" else "full_cycle_success"
        if len(frame) != 100 or not frame[success].isin([True, False, 0, 1]).all():
            raise ValueError(f"invalid 100-episode success sample: {source}")
        index = "episode_id" if paradigm == "BC" else "evaluation_seed"
        if frame[index].duplicated().any():
            raise ValueError(f"duplicate episode identity: {source}")
        frame = frame.set_index(index).sort_index()
        self.cache[key] = frame, meta, success
        return self.cache[key]

    def paired(self, nominal, treated, paradigm, model):
        before, mb, sb = self.episodes(nominal, paradigm, model)
        after, ma, sa = self.episodes(treated, paradigm, model)
        for field in ("evaluation_seed", "checkpoint_path"):
            if mb[field] != ma[field]:
                raise ValueError(f"paired tests differ in {field}: {treated}")
        if not before.index.equals(after.index):
            raise ValueError(f"episode banks differ: {treated}")
        if paradigm == "BC":
            columns = [c for c in before if c.startswith("initial_")]
            if not columns:
                raise ValueError(f"missing initial conditions: {nominal}")
            np.testing.assert_allclose(before[columns], after[columns], rtol=1e-12, atol=1e-12)
        a, b = after[sa].to_numpy(dtype=bool), before[sb].to_numpy(dtype=bool)
        counts = np.array([[np.count_nonzero(a & b), np.count_nonzero(a & ~b)],
                           [np.count_nonzero(~a & b), np.count_nonzero(~a & ~b)]])
        return counts, 100 * (a.astype(int) - b.astype(int)).mean()


def export_tables(inputs):
    timing = inputs.frame("table_3a_display", header=None).astype(str).values.tolist()
    robust = inputs.frame("table_4a_display", header=None).astype(str).values.tolist()
    nominal_bc = inputs.frame("quadrotor_nominal_bc").set_index("architecture")
    timing_bc = inputs.frame("quadrotor_timing_bc")
    timing_rl = inputs.frame("quadrotor_timing_rl")
    nominal_rl = inputs.frame("quadrotor_nominal_rl").set_index("model")
    sensors_rl = inputs.frame("quadrotor_bias_noise_rl").set_index("model")
    legacy_rl = inputs.frame("quadrotor_legacy_position_bias_noise_010").set_index("model")
    robust_bc = inputs.frame("quadrotor_robustness_bc").set_index("architecture")
    plant_rl = inputs.frame("quadrotor_plant_and_impulse_rl").set_index("model")
    records, pairs = [], []
    cells = {}

    def rate(table, row, col, model, paradigm, condition, point, source, raw=False, saved_ci=None):
        percentage = float(point)
        successes, total = int(round(percentage)), 100
        if not np.isclose(percentage, successes):
            raise ValueError("a percentage cannot be converted to a count out of 100")
        if raw:
            frame, _, success = inputs.episodes(source, paradigm, model)
            if int(frame[success].sum()) != successes:
                raise ValueError(f"raw success count differs from displayed cell: {model}/{condition}")
        low, high = wilson(successes, total)
        if saved_ci is not None:
            np.testing.assert_allclose((low, high), saved_ci, atol=1e-10, rtol=0)
        entry = dict(table=table, row=row, column=col, model=model, paradigm=paradigm,
                     condition=condition, estimate=percentage, unit="percent", episodes=total,
                     successes=successes, ci95_low=low, ci95_high=high, method="Wilson score",
                     source=source, raw_episode_count_verified=raw)
        records.append(entry)
        cells[table, row, col] = entry

    model = None
    for row_index, row in enumerate(timing):
        if row[0]:
            model = row[0].rstrip("*")
        time_input = row[1]
        for paradigm, start in (("BC", 2), ("RL", 5)):
            for offset, period in enumerate((5, 10, 20)):
                if paradigm == "BC":
                    selected = timing_bc[(timing_bc.architecture == model) & (timing_bc.controller_ms == period)]
                    if len(selected) > 1:
                        selected = selected[selected.time_input == time_input]
                    raw = model in ("GRU", "LSTM")
                else:
                    mode = time_input.lower() if time_input in ("Matched", "Nominal") else (
                        "independent" if model in ("GRU", "LSTM") else "nominal")
                    selected = timing_rl[(timing_rl.model == model) & (timing_rl.evaluation_dt_ms == period)
                                         & (timing_rl.policy_dt == mode)]
                    raw = True
                if len(selected) != 1:
                    raise ValueError(f"ambiguous timing input: {model}/{time_input}/{period}/{paradigm}")
                selected = selected.iloc[0]
                saved_ci = (selected.ci95_low_pct, selected.ci95_high_pct) if paradigm == "BC" and raw else None
                rate("3a", row_index, start + offset, model, paradigm, f"{time_input}/{period}ms",
                     row[start + offset], selected.source, raw, saved_ci)

    for row_index, row in enumerate(robust):
        model = row[0].rstrip("*")
        for paradigm, start in (("BC", 1), ("RL", 7)):
            for offset, condition in enumerate(("nominal", "plant_10", "plant_20", "impulse")):
                if paradigm == "BC":
                    raw = model in ("GRU", "LSTM")
                    source = robust_bc.loc[model, "source"]
                    if raw:
                        folder = nominal_bc.loc[model, "source_folder"]
                        case = ("nominal", "plant_0.1", "plant_0.2", "velocity_impulse")[offset]
                        source = f"results/{folder}/{case}/{folder}/closed_loop"
                else:
                    raw = True
                    source = nominal_rl.loc[model, "source"] if not offset else plant_rl.loc[
                        model, ("mismatch10_source", "mismatch20_source", "impulse_source")[offset - 1]]
                rate("4a", row_index, start + offset, model, paradigm, condition, row[start + offset], source, raw)
            for offset, kind in enumerate(("bias", "noise"), start=4):
                point = float(row[start + offset].replace("†", ""))
                available = paradigm == "RL" or model in ("GRU", "LSTM")
                entry = dict(table="4a", row=row_index, column=start + offset, model=model,
                             paradigm=paradigm, condition=kind, estimate=point, unit="percentage points",
                             episodes=100, successes=None, ci95_low=None, ci95_high=None,
                             method="unavailable: only paper-reported aggregate change",
                             source=robust_bc.loc[model, "source"] if paradigm == "BC" else "")
                if available:
                    if paradigm == "BC":
                        nominal = nominal_bc.loc[model, "source"]
                        folder = nominal_bc.loc[model, "source_folder"]
                        treated = f"results/{folder}/rate_{kind}/{folder}/closed_loop"
                        channels = "body rates p,q,r"
                    else:
                        nominal = nominal_rl.loc[model, "source"]
                        sensor = sensors_rl.loc[model] if model in ("GRU", "LSTM") else legacy_rl.loc[model]
                        treated = sensor[kind + "_source"]
                        channels = sensor.channels
                    counts, estimate = inputs.paired(nominal, treated, paradigm, model)
                    if not np.isclose(estimate, point):
                        raise ValueError(f"paired delta differs from table: {model}/{paradigm}/{kind}")
                    low, high = paired_newcombe(counts)
                    entry.update(ci95_low=low, ci95_high=high, method="paired Newcombe method 10",
                                 source=treated, nominal_source=nominal, sensor_channels=channels)
                    pairs.append(dict(model=model, paradigm=paradigm, intervention=kind,
                                      both_succeed=int(counts[0, 0]), treated_only=int(counts[0, 1]),
                                      nominal_only=int(counts[1, 0]), both_fail=int(counts[1, 1]),
                                      episodes=int(counts.sum()), delta_pp=estimate, ci95_low=low, ci95_high=high,
                                      nominal_source=nominal, treated_source=treated, sensor_channels=channels))
                records.append(entry)
                cells["4a", row_index, start + offset] = entry
    return {"3a": timing, "4a": robust}, cells, pd.DataFrame(records), pd.DataFrame(pairs)


def interval_text(entry, latex=False):
    if entry["ci95_low"] is None:
        return "--" if latex else "unavailable"
    low, high = entry["ci95_low"], entry["ci95_high"]
    return f"[{low:.1f}, {high:.1f}]"


def write_documents(output, tables, cells):
    note = ("Values are estimates with 95% episode-based confidence intervals, for one trained policy "
            "and 100 evaluation episodes per condition. Success rates use Wilson score intervals; "
            "sensor changes use paired Newcombe method 10 intervals in percentage points. "
            "These are per-cell intervals without a multiple-comparison adjustment. "
            "They do not measure variation across training seeds.")
    headers = {
        "3a": ["Model", "Time input", "BC 5 ms", "BC 10 ms", "BC 20 ms", "RL 5 ms", "RL 10 ms", "RL 20 ms"],
        "4a": ["Model"] + [f"{paradigm} {condition}" for paradigm in ("BC", "RL")
                           for condition in ("nominal", "10%", "20%", "impulse", "bias Δpp", "noise Δpp")],
    }
    markdown = ["# Quadrotor Tables 3 and 4 with 95% confidence intervals", note,
                "[Table 3(a), LaTeX](table_3a_ci.tex) · [Table 4(a), LaTeX](table_4a_ci.tex) · "
                "[Combined LaTeX](quadrotor_confidence_intervals.tex) · [All numerical intervals](intervals.csv) · "
                "[Paired outcome counts](paired_counts.csv)"]
    for key, rows in tables.items():
        number = key[0]
        caption = TABLE_CAPTIONS[key]
        if key == "4a":
            caption += (" Unavailable BC sensor intervals indicate missing paired episode records. "
                        "Impulse intervals retain the displayed denominator of all 100 starts.")
        markdown.extend([f"## Table {number}(a)", caption])
        rendered = ["| " + " | ".join(headers[key]) + " |",
                    "| " + " | ".join(["---"] * len(headers[key])) + " |"]
        latex_rows = []
        for r, row in enumerate(rows):
            md_values, tex_values = [], []
            for c, point in enumerate(row):
                entry = cells.get((key, r, c))
                md = point.replace("*", r"\*")
                tex = tex_escape(point)
                if entry:
                    limits = interval_text(entry)
                    md += " [unavailable]" if limits == "unavailable" else " " + limits
                    tex = r"\shortstack[c]{" + tex + r" \\ {\scriptsize " + interval_text(entry, latex=True) + "}}"
                md_values.append(md)
                tex_values.append(tex)
            rendered.append("| " + " | ".join(md_values) + " |")
            latex_rows.append(" & ".join(tex_values) + r" \\")
        markdown.append("\n".join(rendered))
        if key == "3a":
            spec = "llccc|ccc"
            group = r" & & \multicolumn{3}{c}{Behavioral cloning} & \multicolumn{3}{c}{Reinforcement learning} \\"
            header = r"Model & $\Delta t$ & 5 ms & 10 ms & 20 ms & 5 ms & 10 ms & 20 ms \\"
        else:
            spec = "l|cccccc|cccccc"
            group = r" & \multicolumn{6}{c}{Behavioral cloning} & \multicolumn{6}{c}{Reinforcement learning} \\"
            header = r"Model & Nom. & 10\% & 20\% & $\Delta v$ & Bias & Noise & Nom. & 10\% & 20\% & $\Delta v$ & Bias & Noise \\"
        fragment = (r"\noindent\textbf{Table " + number + "(a).} " + tex_escape(caption) + "\n\n"
                    + r"\noindent " + tex_escape(note + " A dash denotes an unavailable confidence interval.") + "\n"
                    + r"\begin{center}\renewcommand{\arraystretch}{1.45}\resizebox{\linewidth}{!}{\begin{tabular}{"
                    + spec + "}\n" + r"\toprule" + "\n" + group + "\n" + header + "\n" + r"\midrule" + "\n"
                    + "\n".join(latex_rows) + "\n" + r"\bottomrule\end{tabular}}\end{center}" + "\n")
        (output / f"table_{key}_ci.tex").write_text(fragment)
    markdown.extend(["## Method and provenance",
                     "Wilson intervals are computed from the success count out of 100 episodes, including 0/100 and 100/100. "
                     "For the older BC reference rates, counts are reconstructed from the reported integer percentages and stated 100 episodes. "
                     "For new BC and all RL rates, counts are verified against audited episode CSVs.",
                     "Sensor intervals preserve the nominal/intervention episode pairs, checkpoint and evaluation bank. "
                     "BC pairs additionally match all recorded initial-condition fields. Old BC sensor pairings are unavailable; "
                     "those ten cells retain their reported changes with no invented interval. "
                     "The dagger marks the older RL position-channel sensor tests; GRU/LSTM use body-rate tests.",
                     f"Paired interval formula: [statsmodels documentation]({METHOD_URL}); "
                     f"implementation checked against ten independent reference cases in [statsmodels' tests]({REFERENCE_URL}).",
                     "Rebuild from the project root:\n\n```bash\npython scripts/build_quadrotor_confidence_intervals.py\n```",
                     "File hashes and verification counts are recorded in [manifest.json](manifest.json)."])
    (output / "tables.md").write_text("\n\n".join(markdown) + "\n")
    source = [r"\documentclass[a4paper,landscape,10pt]{article}", r"\usepackage[margin=12mm]{geometry}",
              r"\usepackage{graphicx,booktabs,amsmath}", r"\begin{document}",
              r"\input{table_3a_ci.tex}", r"\clearpage", r"\input{table_4a_ci.tex}", r"\end{document}"]
    (output / "quadrotor_confidence_intervals.tex").write_text("\n".join(source) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--quadrotor-root", type=Path, default=QUADROTOR)
    args = parser.parse_args()
    reference_cases = check_reference_values()
    inputs = Inputs(args.root.resolve(), args.quadrotor_root.resolve())
    tables, cells, intervals, pairs = export_tables(inputs)
    if len(intervals) != 144 or len(pairs) != 18 or intervals.ci95_low.notna().sum() != 134:
        raise ValueError("unexpected confidence-interval coverage")
    available = intervals[intervals.ci95_low.notna()]
    if ((available.ci95_low > available.estimate + 1e-10)
            | (available.ci95_high < available.estimate - 1e-10)).any():
        raise ValueError("an interval excludes its estimate")
    output = args.root.resolve() / "report/quadrotor_confidence_intervals"
    output.mkdir(parents=True, exist_ok=True)
    intervals.to_csv(output / "intervals.csv", index=False)
    pairs.to_csv(output / "paired_counts.csv", index=False)
    write_documents(output, tables, cells)
    inputs.record(Path(__file__).resolve())
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), confidence_level=.95,
                    models=list(MODELS), training_seeds_per_condition=1, episodes_per_condition=100,
                    intervals_computed=134, wilson_intervals=116, paired_intervals=18,
                    missing_intervals="10 paper-reference BC sensor deltas: paired episode outcomes unavailable",
                    checks=dict(independent_paired_reference_cases=reference_cases, counts_match_table=True,
                                source_hashes_verified=True, paired_checkpoints_and_banks_verified=True,
                                bc_initial_conditions_match=True, all_intervals_contain_estimates=True),
                    methods=dict(success="Wilson score", sensor_delta="paired Newcombe method 10",
                                 simultaneous_intervals=False, paired_reference=METHOD_URL),
                    source_sha256=inputs.sources,
                    output_sha256={p.name: digest(p) for p in sorted(output.iterdir())
                                   if p.is_file() and p.name != "manifest.json"})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(markdown=str(output / "tables.md"), intervals=134, missing=10,
                          audited_episode_tables=len(inputs.cache), paired_comparisons=len(pairs)), indent=2))


if __name__ == "__main__":
    main()
