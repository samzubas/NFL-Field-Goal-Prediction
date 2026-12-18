# 🏈 Predicting NFL Field Goal Success with Machine Learning

**Author:** Sam Zubas — B.S. Financial Mathematics & Statistics, UC Santa Barbara
**Course:** PSTAT 131 — Statistical Machine Learning (Fall 2026)
**Language:** R (tidyverse / tidymodels, R Markdown)

---

## Overview

Every NFL coach faces the same fourth-down question: *kick it or go for it?* This project builds a classification model that estimates the **probability a field goal attempt is made**, given the kick distance, the weather, the stadium, and the game situation.

Using ten seasons of NFL play-by-play data (2015–2025) from the [`nflreadr`](https://nflreadr.nflverse.com/) / [`nflfastR`](https://www.nflfastr.com/) packages, I filtered every field goal attempt (~11,700 kicks), engineered features, explored the data, and trained and compared several machine learning models to find the one that predicts makes and misses best.

The goal is mainly **predictive**: well-calibrated make probabilities for any kick scenario, which could support in-game decision-making.

## Research Question

> What is the probability that an NFL field goal attempt is successful, and how do distance, weather, playing surface, and game situation affect it?

- **Outcome:** `field_goal_result`, recoded as a binary `made` / `missed` variable
- **Task type:** Binary classification

## Data

| Source | Seasons | Raw size | After filtering to field goals |
|---|---|---|---|
| `nflreadr::load_pbp()` | 2015–2025 | 532,376 plays × 372 variables | 11,764 attempts × 13 variables |

**Predictors used:**

| Variable | Description |
|---|---|
| `kick_distance` | Length of the attempt (yards) |
| `season`, `week` | When the kick happened |
| `kicker_player_name` | Kicker attempting the kick |
| `qtr`, `game_seconds_remaining` | Game clock situation |
| `score_differential` | Kicking team's score margin |
| `roof` | Stadium type (outdoors, dome, closed, open) |
| `surface` | Grass vs. turf type |
| `temp`, `wind` | Weather conditions |

**Handling missing data:** Indoor and closed-roof games have no recorded temperature or wind. These were set to neutral values and flagged with an indoor indicator, since the kick is not affected by the weather.

## Methods

1. **Data cleaning & feature engineering:** filtered field goal plays, recoded the outcome, handled missing weather values for indoor stadiums, and grouped surface/roof types.
2. **Exploratory data analysis:** make rate by distance, distribution of the outcome (class imbalance, since most kicks are made), effects of wind, temperature, roof and surface, trends across seasons, and a correlation plot of numeric predictors.
3. **Data splitting:** stratified train/test split on the outcome so both sets keep the same make/miss balance.
4. **Cross-validation:** stratified *10*-fold cross-validation on the training set to tune hyperparameters and compare models fairly.
5. **Model fitting:** compared five models, such as:
   - Logistic regression 
   - Elastic Net
   - Pruned Decision Tree
   - Random forest
   - Gradient-boosted trees
6. **Model selection:** chose the best model by cross-validated **ROC AUC**, then refit it on the full training set and evaluated it once on the held-out test set.

## Results

<!-- Fill in with your final numbers -->

| Model | CV ROC AUC | Test ROC AUC |
|---|---|---|
| Logistic regression | _0.770_ | — |
| Elastic net | _0.771_ | — |
| Pruned Tree | _0.723_ | — |
| Random forest | _0.764_ | — |
| Boosted trees | _0.768_ | — |
| **Best model: _Elastic Net_** | **_0.771_** | **_0.745_** |

**Key findings:**
- **Kick distance** is by far the strongest predictor: make probability falls steeply beyond ~45 yards.
- _[Add: effect of wind / cold weather / outdoor vs. dome]_
- _[Add: any surprises, e.g., surface type mattering less than expected]_

## Repository Structure

```
├── README.md
├── PSTAT131_FinalProject.Rmd      # Full analysis (code + write-up)
├── PSTAT131_FinalProject.html     # Knitted report
├── data/                          # Processed field goal data (optional)
└── figures/                       # EDA and model plots (optional)
```

## How to Run

1. Install R (≥ 4.3) and RStudio.
2. Install the required packages:
   ```r
   install.packages(c("tidyverse", "tidymodels", "nflreadr", "nflfastR",
                      "corrplot", "knitr", "MASS", "glmnet", "ranger",
                      "xgboost", "kknn", "discrim", "vip"))
   ```
3. Open `PSTAT131_FinalProject.Rmd` and click **Knit**. Data is downloaded automatically through `nflreadr`, so no manual download is needed.

## Future Work

- Add kicker-level history (career and recent accuracy) as a predictor
- Include altitude (e.g., Denver) and precipitation
- Build an expected-points "kick vs. go for it" decision tool on top of the make-probability model

## Acknowledgments

- Data from the [nflverse](https://nflverse.nflverse.com/) project (`nflreadr`, `nflfastR`)
- PSTAT 131, UC Santa Barbara


