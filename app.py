"""
Interactive dashboard - Health Strain & Recovery Index (10Alytics Global Hackathon 2026).

Run:  python analysis.py      (once, creates ./outputs)
      streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" if (ROOT / "outputs").is_dir() else ROOT  # supports a flat folder layout
FOOTER = "Synthetic data from the 10Alytics case study - not real health system performance."
PHASES = ["Pre-Pandemic", "Acute Pandemic", "Recovery", "Post-Pandemic"]

st.set_page_config(page_title="Health Strain & Recovery Index", layout="wide")


@st.cache_data
def load():
    ct = pd.read_csv(OUT / "country_index.csv")
    reg = pd.read_csv(OUT / "region_index.csv")
    q = pd.read_csv(OUT / "quarterly_country.csv")
    wf = pd.read_csv(OUT / "workforce_country_year.csv")
    f = json.loads((OUT / "headline_findings.json").read_text())
    return ct, reg, q, wf, f


ct, reg, q, wf, f = load()

st.title("Health Strain & Recovery Index")
st.caption("Which health systems were hit hardest, which recovered, and where to act first. " + FOOTER)

# ---------------------------------------------------------------- filters
st.sidebar.header("Filters")
income = st.sidebar.multiselect("Income group", sorted(ct.income_group.unique()), default=sorted(ct.income_group.unique()))
who = st.sidebar.multiselect("WHO region", sorted(ct.who_region.unique()), default=sorted(ct.who_region.unique()))
ctf = ct[ct.income_group.isin(income) & ct.who_region.isin(who)]
if ctf.empty:
    st.warning("No countries match these filters.")
    st.stop()
regf = reg[reg.country_id.isin(ctf.country_id)]
qf = q[q.country_id.isin(ctf.country_id)]

# ---------------------------------------------------------------- KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Countries shown", len(ctf))
k2.metric("Back to pre-pandemic elective waits", f"{int(ctf.wait_recovered.sum())} / {len(ctf)}")
k3.metric("Avg elective wait, 2023-24", f"{ctf.post_wait_weeks.mean():.1f} wks",
          f"{ctf.post_wait_weeks.mean() - ctf.pre_wait_weeks.mean():+.1f} vs pre-pandemic", delta_color="inverse")
k4.metric("Regions still 'hit hard, stuck'", int((regf.segment == "Hit hard, still stuck").sum()))

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["The shock", "Strain vs recovery", "Workforce", "Act first", "Method"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.subheader("The shock in acute care, quarter by quarter")
    LABELS = {"icu_occupancy_pct": "ICU occupancy (%)",
              "ed_4hr_pct": "Emergency dept seen within 4 hours (%)",
              "elective_wait_weeks": "Elective wait (weeks)",
              "excess_mortality_per_100k": "Excess mortality per 100k"}
    metric = st.selectbox("Measure", list(LABELS), format_func=lambda k: LABELS[k])
    g = qf.groupby(["date_id", "year_quarter"])[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axvspan(9.5, 15.5, color="#f9d9d4", lw=0)
    ax.axvspan(15.5, 20.5, color="#fdf1c9", lw=0)
    ax.plot(g.date_id, g[metric], color="#1f3b73", lw=2)
    ax.set_xticks(g.date_id[::4])
    ax.set_xticklabels(g.year_quarter[::4], fontsize=8)
    ax.set_title("Pink = acute pandemic phase, yellow = recovery phase")
    fig.text(0.01, 0.005, FOOTER, fontsize=7, color="#666")
    st.pyplot(fig)
    st.markdown(
        f"**Key reading:** ICU occupancy is back to its pre-pandemic level "
        f"({f['phase_means']['Pre-Pandemic']['icu_occupancy_pct']}% before, "
        f"{f['phase_means']['Post-Pandemic']['icu_occupancy_pct']}% in 2023-24), but emergency 4-hour performance "
        f"bottomed in {f['ed_worst_quarter']['quarter']} and elective waits are still "
        f"{f['phase_means']['Post-Pandemic']['elective_wait_weeks']} weeks against "
        f"{f['phase_means']['Pre-Pandemic']['elective_wait_weeks']} before.")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Strain vs recovery")
    colors = {"Hit hard, still stuck": "#c0392b", "Hit hard, bounced back": "#e67e22",
              "Resilient": "#27ae60", "Mild hit, slow to normal": "#7f8c8d"}
    fig, ax = plt.subplots(figsize=(9, 6))
    for seg, c in colors.items():
        d = ctf[ctf.segment == seg]
        ax.scatter(d.strain_score, d.recovery_score, s=40 + 9 * d.population_millions ** 0.5, color=c, alpha=0.75, label=seg)
        for r in d.itertuples():
            ax.annotate(r.iso3, (r.strain_score, r.recovery_score), fontsize=7, ha="center", va="center")
    ax.axvline(ct.strain_score.median(), color="#999", ls="--", lw=0.8)
    ax.axhline(ct.recovery_score.median(), color="#999", ls="--", lw=0.8)
    ax.set_xlabel("Strain score (how hard the shock hit) ->")
    ax.set_ylabel("Recovery score (closeness to pre-pandemic normal) ->")
    ax.legend(fontsize=8, loc="lower left", markerscale=0.4)
    fig.text(0.01, 0.005, FOOTER, fontsize=7, color="#666")
    st.pyplot(fig)

    st.subheader("Country scores")
    show = ctf[["country_name", "who_region", "income_group", "strain_score", "recovery_score",
                "efficiency_score", "priority_score", "pre_wait_weeks", "post_wait_weeks", "segment"]].round(1)
    st.dataframe(show.sort_values("priority_score", ascending=False), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Staff burnout and vacancies")
    w = wf[wf.iso3.isin(ctf.iso3)].groupby("survey_year")[["burnout_index", "vacancy_rate_pct"]].mean()
    c1, c2 = st.columns(2)
    c1.line_chart(w.burnout_index, height=260)
    c1.caption("Average burnout index by survey year")
    c2.line_chart(w.vacancy_rate_pct, height=260)
    c2.caption("Average vacancy rate (%) by survey year")
    st.markdown(
        f"Burnout peaked in **{f['burnout_peak']['year']}** at **{f['burnout_peak']['value']}** and has eased since. "
        f"Across all region-years, burnout and vacancy rates move together (r = **{f['burnout_vacancy_corr']}**).")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Where to act first")
    st.caption("Priority score = 40% strain + 40% (100 - recovery) + 20% staff burnout.")
    n = st.slider("Number of regions", 5, 30, 10)
    top = regf.sort_values("priority_score", ascending=False).head(n)[
        ["system_name", "country_name", "priority_score", "strain_score", "recovery_score", "burnout_post", "segment"]].round(1)
    st.dataframe(top, use_container_width=True, hide_index=True)
    st.download_button("Download full region table (CSV)", reg.to_csv(index=False), "region_index.csv", "text/csv")

# ---------------------------------------------------------------- tab 5
with tab5:
    st.subheader("How the scores are built")
    st.markdown(
        """
**Phases** (from the case-study brief): Pre-Pandemic to 2020 Q1, Acute to 2021 Q3, Recovery to 2022 Q4, Post-Pandemic 2023-24.

**Strain score (0-100, higher = hit harder):** average of standardised scores for ICU occupancy rise (acute vs pre),
peak drop in emergency 4-hour performance, rise in elective wait (acute vs pre) and excess mortality in the acute phase.

**Recovery score (0-100, higher = closer to normal):** 100 minus the scaled average gap between 2023-24 and the
pre-pandemic level for ICU occupancy, emergency 4-hour performance and elective waits.
A measure counts as recovered when elective waits are within 10%, ED 4-hour performance within 3 points and ICU
occupancy within 3 points of pre-pandemic.

**Efficiency score (0-100):** 2023-24 outcomes (ED 4-hour, elective wait, readmissions) compared with what health
spending, doctors, nurses and beds would predict. Above 50 = better than expected for the resources.

**Priority score:** 40% strain + 40% (100 - recovery) + 20% scaled staff burnout.

**Limits:** the data is simulated, scores are relative rankings within these 32 countries, and none of this proves cause.
Supply, wastage and environmental measures are not in the data, so only operating proxies (readmissions, length of stay,
resource use relative to outcomes) are used.
        """
    )
