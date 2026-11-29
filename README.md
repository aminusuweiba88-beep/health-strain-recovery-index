# Health Strain & Recovery Index

**10Alytics Global Hackathon 2026 | Health track | Team: _[team match 318]_ | Members: _[Aminu Suweiba], [Turqan Cıraqaov]

> All figures use the **simulated** case-study dataset (32 countries, 212 health system regions, 2018-2024). They are not real health system performance.

## The problem

Health systems must serve more patients while keeping supplies available and cutting avoidable waste. Before deciding where to add capacity or spend, a regional health authority needs to know three things: **which systems were hit hardest by the pandemic shock, which have recovered, and which use their resources most efficiently.**

## What we built

A transparent **three-score index** for every region and country, plus a priority list and an interactive dashboard.

| Score (0-100) | Question it answers | Built from |
|---|---|---|
| **Strain** | How hard did the acute shock hit? | ICU occupancy rise, peak drop in emergency 4-hour performance, elective wait rise, acute excess mortality |
| **Recovery** | How close is 2023-24 to pre-pandemic normal? | Gap in ICU occupancy, ED 4-hour performance and elective wait vs pre-pandemic |
| **Efficiency** | Are outcomes better or worse than resources predict? | 2023-24 outcomes vs what spend, doctors, nurses and beds predict (linear model) |
| **Priority** | Where should support go first? | 40% strain + 40% (100 - recovery) + 20% staff burnout |

Each input is standardised (z-score) and averaged, then scaled to 0-100. Phases follow the brief: Pre-Pandemic to 2020 Q1, Acute to 2021 Q3, Recovery to 2022 Q4, Post-Pandemic 2023-24.
A measure counts as **recovered** when elective waits are within 10%, ED 4-hour performance within 3 points, and ICU occupancy within 3 points of the pre-pandemic level.

## Key findings

1. **ICU recovered; waiting lists and emergency care did not.** ICU occupancy went 72.3% -> 81.8% -> 72.2% (pre / acute / 2023-24), but elective waits went 9.2 -> 15.2 -> **12.2 weeks**.
2. **Only 5 of 32 countries are back to pre-pandemic elective waits** (within 10%): Denmark, Finland, Germany, Norway and Sweden. The other 27 average 3.3 weeks above their starting point (population-weighted).
3. **Emergency care hit bottom after the acute phase.** ED 4-hour performance fell furthest in **2022 Q3 (64.6%)**, and in 2023-24 every region is still at least 5.4 points below its pre-pandemic level (average gap 10.8 points). **No region is fully recovered on all three measures.**
4. **The UK nearly doubled its waits** (8.0 -> 15.6 weeks, 1.96x), and waits kept rising after the acute phase. France (+77%) and the Netherlands (+58%) are also far from recovered.
5. **The ICU shock varied enormously:** +19.9 points in Egypt, +18.4 in Nigeria, +17.0 in the Netherlands, versus +0.5 in Australia and +3.2 in New Zealand.
6. **Staff burnout peaked in 2022 (72.3) and has eased to 63.7**; burnout and vacancy rates move together (r = 0.58).
7. **Spending and staffing explain only part of recovery.** Across regions, spend vs recovery r = 0.21, beds vs strain r = -0.25, and resources explain about 42% of 2023-24 outcome differences. More money alone is not a reliable predictor.
8. **Priority list:** the regions needing support first are in Austria (Regions 03, 04, 01, 08), Egypt (Regions 02, 01), India (Regions 01, 02), Rwanda (Region 02) and Ireland (Region 06).

**Headline recommendation:** target support at the 61 "hit hard, still stuck" regions, prioritise **elective backlog and emergency-department flow** (not ICU capacity), and pair it with workforce retention, since burnout and vacancies rise together.

## Impact measurement

- Elective wait gap vs pre-pandemic: weeks above baseline per country (3.3 weeks for the 27 countries not recovered).
- ED 4-hour gap vs pre-pandemic: points below baseline (10.8 on average).
- Regions moved from "stuck" to "recovered" if the priority list is acted on (target metric for a follow-up).

## Limits and honest caveats

- **Synthetic data.** Findings describe this scenario, not real systems.
- **No direct supply, wastage or environmental columns.** The brief asks about these, but the dataset has none. We use operating proxies only (readmissions, length of stay, outcomes relative to resources) and do not claim measured waste or emissions.
- **Descriptive, not causal.** Correlations do not show that any factor caused slower recovery.
- **Phases were derived** from `date_id` (quarters counted from 2018 Q1) because `date.csv` was not available. If you add `date.csv` to `data/`, the code uses it automatically.
- **Scores are relative** rankings within these 32 countries, and thresholds (10% / 3 points) are our choice and are adjustable at the top of `analysis.py`.
- Efficiency is a model residual; a high score means better than predicted for the resources, not proof of good management.

## Run it

```bash
pip install -r requirements.txt
python analysis.py          # builds ./outputs (tables, findings, charts)
streamlit run app.py        # interactive dashboard
pip install jupyter        # only needed for the notebook
jupyter notebook health_strain_index.ipynb
```

## Repository contents

| Path | What it is |
|---|---|
| `data/` | Case-study CSVs used (health_system, fact_health_performance, workforce, country) |
| `analysis.py` | Cleaning, the four scores, findings and charts |
| `health_strain_index.ipynb` | Notebook walkthrough |
| `app.py` | Streamlit dashboard |
| `outputs/` | `country_index.csv`, `region_index.csv`, `headline_findings.json`, five charts |

## Deployment

Dashboard: _[add your Streamlit Community Cloud link here after deploying]_. Demo video: _[add link or file]_.
