"""
Health Strain & Recovery Index
10Alytics Global Hackathon 2026 - Health track

Run:  python analysis.py
Reads the case-study CSVs in ./data and writes tables, findings and charts to ./outputs.
All figures come from SIMULATED data supplied by the hackathon.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
# Works with two layouts: data/ + outputs/ subfolders, or everything in one flat folder
# (easier to upload to GitHub from a phone).
FLAT = not (ROOT / "data").is_dir()
DATA = ROOT if FLAT else ROOT / "data"
OUT = ROOT if FLAT else ROOT / "outputs"

PHASES = ["Pre-Pandemic", "Acute Pandemic", "Recovery", "Post-Pandemic"]
PHASE_COLORS = ["#e8eef7", "#f9d9d4", "#fdf1c9", "#dff1df"]
FOOTER = "Synthetic data from the 10Alytics case study - not real health system performance."

PERF_COLS = [
    "beds_per_1000", "icu_occupancy_pct", "ed_4hr_pct", "elective_wait_weeks",
    "excess_mortality_per_100k", "mortality_per_1000", "readmission_30d_pct",
    "avg_length_of_stay_days", "respiratory_illness_pct", "health_spend_per_capita_usd",
]

# Recovery thresholds (documented in README): each acute-care measure counts as "recovered"
# when its 2023-24 level is back near the pre-pandemic level.
WAIT_TOLERANCE_PCT = 10   # elective wait at most 10% above pre-pandemic
ED_TOLERANCE_PTS = 3      # ED 4-hour performance at most 3 points below pre-pandemic
ICU_TOLERANCE_PTS = 3     # ICU occupancy at most 3 points above pre-pandemic


# ----------------------------------------------------------------------------- helpers
def z(s):
    """Standard score (population std)."""
    return (s - s.mean()) / s.std(ddof=0)


def to100(s):
    """Min-max scale to 0-100."""
    return 100 * (s - s.min()) / (s.max() - s.min())


def phase_from_id(date_id):
    """Fallback when date.csv is absent: date_id counts quarters from 2018 Q1.
    Phases follow the case-study brief (Pre to 2020 Q1, Acute to 2021 Q3, Recovery to 2022 Q4)."""
    if date_id <= 9:
        return "Pre-Pandemic"
    if date_id <= 15:
        return "Acute Pandemic"
    if date_id <= 20:
        return "Recovery"
    return "Post-Pandemic"


def wmean(df, col, w="population_thousands"):
    return np.average(df[col], weights=df[w])


# ----------------------------------------------------------------------------- load
def load():
    hs = pd.read_csv(DATA / "health_system.csv")
    perf = pd.read_csv(DATA / "fact_health_performance.csv")
    wf = pd.read_csv(DATA / "workforce.csv")
    ctry = pd.read_csv(DATA / "country.csv")

    date_file = DATA / "date.csv"
    if date_file.exists():
        date = pd.read_csv(date_file)
        keep = [c for c in ["date_id", "year", "quarter", "year_quarter", "pandemic_phase"] if c in date.columns]
        date = date[keep].rename(columns={"pandemic_phase": "phase"})
    else:
        ids = sorted(perf.date_id.unique())
        date = pd.DataFrame({"date_id": ids})
        date["year"] = 2018 + (date.date_id - 1) // 4
        date["quarter"] = (date.date_id - 1) % 4 + 1
        date["year_quarter"] = date.year.astype(str) + " Q" + date.quarter.astype(str)
        date["phase"] = date.date_id.map(phase_from_id)

    perf = perf.merge(date, on="date_id").merge(
        hs[["system_id", "system_code", "system_name", "area_type", "population_thousands", "hospitals_count"]],
        on="system_id",
    ).merge(ctry, on="country_id")
    wf = wf.merge(
        hs[["system_id", "system_code", "system_name", "population_thousands"]], on="system_id"
    ).merge(ctry, on="country_id")
    return hs, perf, wf, ctry, date


# ----------------------------------------------------------------------------- indices
def region_indices(perf, wf, hs, ctry):
    g = perf.groupby(["system_id", "phase"])[PERF_COLS].mean()
    pre, acu, rec, post = (g.xs(p, level="phase") for p in PHASES)

    reg = pd.DataFrame(index=pre.index)

    # --- 1. STRAIN: how hard the acute shock hit (higher = worse)
    reg["icu_rise_pts"] = acu.icu_occupancy_pct - pre.icu_occupancy_pct
    reg["ed_drop_peak_pts"] = pre.ed_4hr_pct - np.minimum(acu.ed_4hr_pct, rec.ed_4hr_pct)
    reg["wait_rise_acute_pct"] = 100 * (acu.elective_wait_weeks / pre.elective_wait_weeks - 1)
    reg["excess_mortality_acute"] = acu.excess_mortality_per_100k
    strain_raw = pd.concat(
        [z(reg.icu_rise_pts), z(reg.ed_drop_peak_pts), z(reg.wait_rise_acute_pct), z(reg.excess_mortality_acute)],
        axis=1,
    ).mean(axis=1)
    reg["strain_score"] = to100(strain_raw)

    # --- 2. RECOVERY: how close 2023-24 is to the pre-pandemic baseline (higher = better)
    reg["icu_gap_pts"] = post.icu_occupancy_pct - pre.icu_occupancy_pct
    reg["ed_gap_pts"] = pre.ed_4hr_pct - post.ed_4hr_pct
    reg["wait_gap_pct"] = 100 * (post.elective_wait_weeks / pre.elective_wait_weeks - 1)
    gap_raw = pd.concat([z(reg.icu_gap_pts), z(reg.ed_gap_pts), z(reg.wait_gap_pct)], axis=1).mean(axis=1)
    reg["recovery_score"] = 100 - to100(gap_raw)
    reg["wait_recovered"] = reg.wait_gap_pct <= WAIT_TOLERANCE_PCT
    reg["ed_recovered"] = reg.ed_gap_pts <= ED_TOLERANCE_PTS
    reg["icu_recovered"] = reg.icu_gap_pts <= ICU_TOLERANCE_PTS
    reg["measures_recovered"] = reg[["wait_recovered", "ed_recovered", "icu_recovered"]].sum(axis=1)
    reg["fully_recovered"] = reg.measures_recovered == 3

    # --- 3. EFFICIENCY: 2023-24 outcomes relative to what spending + staffing + beds predict
    wf_post = wf[wf.survey_year >= 2023].groupby("system_id")[
        ["doctors_per_1000", "nurses_per_1000", "vacancy_rate_pct", "burnout_index"]
    ].mean()
    outcome = (z(post.ed_4hr_pct) - z(post.elective_wait_weeks) - z(post.readmission_30d_pct)) / 3
    X = pd.DataFrame(
        {
            "log_spend": np.log(post.health_spend_per_capita_usd),
            "doctors": wf_post.doctors_per_1000,
            "nurses": wf_post.nurses_per_1000,
            "beds": post.beds_per_1000,
        }
    )
    model = LinearRegression().fit(X, outcome)
    resid = outcome - model.predict(X)
    reg["efficiency_score"] = to100(resid)
    reg["outcome_r2_explained_by_resources"] = model.score(X, outcome)

    # --- workforce pressure
    reg["burnout_post"] = wf_post.burnout_index
    reg["vacancy_post"] = wf_post.vacancy_rate_pct

    # --- priority list: hit hard, not recovered, staff stretched
    reg["priority_score"] = (
        0.4 * reg.strain_score + 0.4 * (100 - reg.recovery_score) + 0.2 * to100(reg.burnout_post)
    )

    # --- quadrant label (median split)
    hi_s = reg.strain_score >= reg.strain_score.median()
    hi_r = reg.recovery_score >= reg.recovery_score.median()
    reg["segment"] = np.select(
        [hi_s & hi_r, hi_s & ~hi_r, ~hi_s & hi_r],
        ["Hit hard, bounced back", "Hit hard, still stuck", "Resilient"],
        default="Mild hit, slow to normal",
    )

    # spend and resources for context
    reg["spend_per_capita_post"] = post.health_spend_per_capita_usd
    reg["pre_wait_weeks"] = pre.elective_wait_weeks
    reg["post_wait_weeks"] = post.elective_wait_weeks

    reg = reg.reset_index().merge(
        hs[["system_id", "system_code", "system_name", "area_type", "population_thousands", "country_id"]],
        on="system_id",
    ).merge(ctry, on="country_id")
    return reg


def country_table(reg, perf):
    score_cols = ["strain_score", "recovery_score", "efficiency_score", "priority_score", "burnout_post"]
    rows = []
    for cid, d in reg.groupby("country_id"):
        row = {"country_id": cid}
        for c in score_cols:
            row[c] = wmean(d, c)
        row["regions"] = len(d)
        row["regions_wait_recovered"] = int(d.wait_recovered.sum())
        rows.append(row)
    ct = pd.DataFrame(rows).merge(
        reg[["country_id", "iso3", "country_name", "who_region", "income_group", "is_oecd_member",
             "is_eu_member", "healthcare_model", "population_millions"]].drop_duplicates("country_id"),
        on="country_id",
    )

    # simple (unweighted) phase means for the headline numbers
    gp = perf.groupby(["country_id", "phase"])[PERF_COLS].mean()
    pre, acu, post = (gp.xs(p, level="phase") for p in ["Pre-Pandemic", "Acute Pandemic", "Post-Pandemic"])
    ct = ct.merge(
        pd.DataFrame(
            {
                "country_id": pre.index,
                "pre_wait_weeks": pre.elective_wait_weeks.values,
                "post_wait_weeks": post.elective_wait_weeks.values,
                "wait_post_vs_pre": (post.elective_wait_weeks / pre.elective_wait_weeks).values,
                "icu_rise_pts": (acu.icu_occupancy_pct - pre.icu_occupancy_pct).values,
            }
        ),
        on="country_id",
    )
    ct["wait_recovered"] = ct.wait_post_vs_pre <= 1 + WAIT_TOLERANCE_PCT / 100

    hi_s = ct.strain_score >= ct.strain_score.median()
    hi_r = ct.recovery_score >= ct.recovery_score.median()
    ct["segment"] = np.select(
        [hi_s & hi_r, hi_s & ~hi_r, ~hi_s & hi_r],
        ["Hit hard, bounced back", "Hit hard, still stuck", "Resilient"],
        default="Mild hit, slow to normal",
    )
    return ct.sort_values("priority_score", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- findings
def findings(perf, wf, reg, ct):
    f = {}
    ph = perf.groupby("phase")[["icu_occupancy_pct", "ed_4hr_pct", "elective_wait_weeks",
                                "excess_mortality_per_100k"]].mean().reindex(PHASES).round(1)
    f["phase_means"] = ph.to_dict(orient="index")

    q = perf.groupby(["date_id", "year_quarter"]).ed_4hr_pct.mean().reset_index()
    low = q.loc[q.ed_4hr_pct.idxmin()]
    f["ed_worst_quarter"] = {"quarter": low.year_quarter, "ed_4hr_pct": round(low.ed_4hr_pct, 1)}

    rec_n = int(ct.wait_recovered.sum())
    f["countries_wait_recovered"] = {
        "count": rec_n, "of": len(ct),
        "names": sorted(ct.loc[ct.wait_recovered, "country_name"].tolist()),
    }
    nr = ct[~ct.wait_recovered]
    f["wait_gap_weeks_not_recovered_popweighted"] = round(
        float(np.average(nr.post_wait_weeks - nr.pre_wait_weeks, weights=nr.population_millions)), 1
    )

    uk = ct[ct.iso3 == "GBR"].iloc[0]
    f["united_kingdom_wait"] = {"pre": round(uk.pre_wait_weeks, 1), "post": round(uk.post_wait_weeks, 1),
                                "ratio": round(uk.wait_post_vs_pre, 2)}
    top_icu = ct.sort_values("icu_rise_pts", ascending=False).head(3)
    low_icu = ct.sort_values("icu_rise_pts").head(3)
    f["icu_rise_largest"] = {r.country_name: round(r.icu_rise_pts, 1) for r in top_icu.itertuples()}
    f["icu_rise_smallest"] = {r.country_name: round(r.icu_rise_pts, 1) for r in low_icu.itertuples()}

    by = wf.groupby("survey_year")[["burnout_index", "vacancy_rate_pct"]].mean().round(1)
    f["burnout_by_year"] = by.burnout_index.to_dict()
    f["burnout_peak"] = {"year": int(by.burnout_index.idxmax()), "value": float(by.burnout_index.max())}
    f["burnout_vacancy_corr"] = round(float(wf.burnout_index.corr(wf.vacancy_rate_pct)), 2)

    f["regions_by_segment"] = reg.segment.value_counts().to_dict()
    n = len(reg)
    f["regions_recovered_by_measure"] = {
        "elective_wait_within_10pct": int(reg.wait_recovered.sum()),
        "icu_within_3pts": int(reg.icu_recovered.sum()),
        "ed_4hr_within_3pts": int(reg.ed_recovered.sum()),
        "all_three": int(reg.fully_recovered.sum()),
        "of": n,
    }
    f["ed_4hr_gap_vs_pre_pandemic_pts"] = {
        "mean": round(float(reg.ed_gap_pts.mean()), 1),
        "smallest_region_gap": round(float(reg.ed_gap_pts.min()), 1),
    }
    f["top10_priority_regions"] = [
        {"region": r.system_name, "country": r.country_name, "priority": round(r.priority_score, 1),
         "strain": round(r.strain_score, 1), "recovery": round(r.recovery_score, 1)}
        for r in reg.sort_values("priority_score", ascending=False).head(10).itertuples()
    ]

    # Pattern tests: report even when there is no relationship.
    f["pattern_tests_region_level_r"] = {
        "spend_vs_recovery_score": round(float(reg.spend_per_capita_post.corr(reg.recovery_score)), 2),
        "beds_vs_strain_score": round(float(perf.groupby("system_id").beds_per_1000.mean().corr(
            reg.set_index("system_id").strain_score)), 2),
        "burnout_vs_recovery_score": round(float(reg.burnout_post.corr(reg.recovery_score)), 2),
        "resources_explain_outcomes_R2": round(float(reg.outcome_r2_explained_by_resources.iloc[0]), 2),
    }

    inc = perf.groupby(["income_group", "phase"]).elective_wait_weeks.mean().unstack().reindex(columns=PHASES)
    f["elective_wait_by_income_group"] = inc.round(1).to_dict(orient="index")
    return f


# ----------------------------------------------------------------------------- charts
def _save(fig, name):
    fig.text(0.01, 0.005, FOOTER, fontsize=7, color="#666")
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def chart_phase_trends(perf):
    q = perf.groupby(["date_id", "year_quarter", "phase"])[
        ["icu_occupancy_pct", "ed_4hr_pct", "elective_wait_weeks", "excess_mortality_per_100k"]
    ].mean().reset_index()
    titles = {"icu_occupancy_pct": "ICU occupancy (%)", "ed_4hr_pct": "Emergency dept seen within 4 hours (%)",
              "elective_wait_weeks": "Elective wait (weeks)", "excess_mortality_per_100k": "Excess mortality per 100k"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, (col, title) in zip(axes.ravel(), titles.items()):
        for p, c in zip(PHASES, PHASE_COLORS):
            ids = q[q.phase == p].date_id
            ax.axvspan(ids.min() - 0.5, ids.max() + 0.5, color=c, lw=0)
        ax.plot(q.date_id, q[col], color="#1f3b73", lw=2)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(q.date_id[::4])
        ax.set_xticklabels(q.year_quarter[::4], fontsize=7)
    fig.suptitle("The shock in acute care: average across 212 regions (shaded = pandemic phase)", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    _save(fig, "01_phase_trends.png")


def chart_quadrant(ct):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = {"Hit hard, still stuck": "#c0392b", "Hit hard, bounced back": "#e67e22",
              "Resilient": "#27ae60", "Mild hit, slow to normal": "#7f8c8d"}
    for seg, c in colors.items():
        d = ct[ct.segment == seg]
        ax.scatter(d.strain_score, d.recovery_score, s=40 + 9 * np.sqrt(d.population_millions), color=c, alpha=0.75)
        for r in d.itertuples():
            ax.annotate(r.iso3, (r.strain_score, r.recovery_score), fontsize=7, ha="center", va="center")
    ax.axvline(ct.strain_score.median(), color="#999", ls="--", lw=0.8)
    ax.axhline(ct.recovery_score.median(), color="#999", ls="--", lw=0.8)
    ax.set_xlabel("Strain score (how hard the acute shock hit) ->")
    ax.set_ylabel("Recovery score (how close to pre-pandemic normal) ->")
    ax.set_title("Strain vs recovery by country (bubble = population)")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=seg)
               for seg, c in colors.items()]
    ax.legend(handles=handles, fontsize=8, loc="lower left")
    _save(fig, "02_strain_vs_recovery.png")


def chart_elective(ct):
    d = ct.sort_values("wait_post_vs_pre")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(d.country_name, (d.wait_post_vs_pre - 1) * 100,
            color=np.where(d.wait_recovered, "#27ae60", "#c0392b"))
    ax.axvline(WAIT_TOLERANCE_PCT, color="#444", ls="--", lw=0.8)
    ax.set_xlabel("Elective wait in 2023-24 vs pre-pandemic (% change)")
    ax.set_title(f"Who recovered on elective waits? Green = within {WAIT_TOLERANCE_PCT}% of pre-pandemic level")
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, "03_elective_recovery.png")


def chart_workforce(wf):
    by = wf.groupby("survey_year")[["burnout_index", "vacancy_rate_pct"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.plot(by.index, by.burnout_index, color="#c0392b", lw=2, label="Burnout index")
    ax.set_ylabel("Burnout index (0-100)")
    ax2 = ax.twinx()
    ax2.plot(by.index, by.vacancy_rate_pct, color="#1f3b73", lw=2, label="Vacancy rate (%)")
    ax2.set_ylabel("Vacancy rate (%)")
    ax.set_title("Staff burnout and vacancies, by survey year")
    axes[1].scatter(wf.vacancy_rate_pct, wf.burnout_index, s=6, alpha=0.35, color="#1f3b73")
    r = wf.burnout_index.corr(wf.vacancy_rate_pct)
    axes[1].set_xlabel("Vacancy rate (%)")
    axes[1].set_ylabel("Burnout index")
    axes[1].set_title(f"Every region-year: correlation r = {r:.2f}")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "04_workforce.png")


def chart_priority(reg):
    d = reg.sort_values("priority_score", ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(d.system_name, d.priority_score, color="#c0392b")
    ax.set_xlabel("Priority score (0-100): strain + slow recovery + staff burnout")
    ax.set_title("Top 10 regions to support first")
    ax.tick_params(axis="y", labelsize=8)
    _save(fig, "05_priority_regions.png")


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    hs, perf, wf, ctry, date = load()
    reg = region_indices(perf, wf, hs, ctry)
    ct = country_table(reg, perf)
    f = findings(perf, wf, reg, ct)

    reg.to_csv(OUT / "region_index.csv", index=False)
    ct.to_csv(OUT / "country_index.csv", index=False)
    perf.groupby(["country_id", "country_name", "iso3", "income_group", "who_region", "date_id", "year_quarter", "phase"])[
        PERF_COLS].mean().round(2).reset_index().to_csv(OUT / "quarterly_country.csv", index=False)
    wf.groupby(["country_name", "iso3", "survey_year"])[
        ["doctors_per_1000", "nurses_per_1000", "vacancy_rate_pct", "burnout_index"]
    ].mean().round(2).reset_index().to_csv(OUT / "workforce_country_year.csv", index=False)
    (OUT / "headline_findings.json").write_text(json.dumps(f, indent=2, default=str))

    chart_phase_trends(perf)
    chart_quadrant(ct)
    chart_elective(ct)
    chart_workforce(wf)
    chart_priority(reg)
    return f


if __name__ == "__main__":
    res = main()
    print(json.dumps(res, indent=2, default=str))
