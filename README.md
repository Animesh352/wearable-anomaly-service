# wearable-anomaly-service

[![CI](https://github.com/Animesh352/wearable-anomaly-service/actions/workflows/ci.yml/badge.svg)](https://github.com/Animesh352/wearable-anomaly-service/actions/workflows/ci.yml)

A small service that watches a person's overnight resting heart rate from a smartwatch and flags nights that look unusual for that person. It is trained and evaluated on the public Stanford COVID-19 Wearables data (about 2,000 people, 249k person-days), packaged as a FastAPI app in Docker, and checks its own inputs for drift.

The main finding is a plain one. A simple overnight rule (heart rate several bpm above the person's long-run median) does as well as a robust z-score, CUSUM, and an isolation forest once they are all held to the same false alert rate. In 5-fold cross-validation over all 64 usable COVID-19 cases, at about one false alert every two months, each detector catches between 44% and 55% of cases. All five beat chance, and their confidence intervals overlap almost completely. Combining detectors or training a classifier on the labels did not clearly do better either. The service ships the simple rule, which caught 35 of 64 (0.55, 95% CI 0.42 to 0.67) against a chance rate of 0.37.

This is a portfolio project about building and evaluating a monitoring service. It is not a medical device and should not be used to diagnose anything.

## How it works

```mermaid
flowchart LR
    A[Watch export<br>heart rate + steps] --> B[Daily features<br>resting minutes, night RHR, steps]
    B --> C[(SQLite<br>per-user history)]
    C --> D[Personal baseline<br>past nights only]
    D --> E[Score + 3-night smoothing]
    E --> F{Above threshold?}
    F -->|yes| G[Alert]
    F -->|no| H[OK]
    C --> I[Drift check<br>PSI and KS vs. training reference]
    I --> J["/metrics endpoint<br>scraped by Prometheus"]
```

A minute counts as resting when there is a heart rate reading and no steps in that minute or the 11 minutes before it. Each night (00:00 to 06:59) is reduced to a handful of numbers: the median resting heart rate, its 10th percentile and spread, how many resting minutes there were, plus daytime resting heart rate and total steps for the same date.

Every score uses only nights before the one being scored, so the offline evaluation and the live service run the same code and neither can see the future. There is a unit test for this.

The five detectors:

| Name | What it does |
|---|---|
| rule_delta | Night resting HR minus the median of all earlier nights, in bpm |
| rhr_z | Robust z-score of night resting HR against the last 28 days (median and MAD) |
| cusum | One-sided CUSUM on that z-score (k = 0.5) |
| multi_z | Mean of four robust z-scores (night RHR, night HR 10th percentile, day RHR, steps) |
| iforest | Isolation forest on five robust z-scores, fit on dev-split people without a COVID-19 label |

A person needs 10 usable nights before any score is produced. All scores are averaged over the last 3 nights before thresholding.

## Data

The heart rate and step data is the Phase 2 release of the Stanford COVID-19 Wearables study (Alavi et al., "Real-time alerting system for COVID-19 and other stress events using wearable data", Nature Medicine, 2022). It is a public 5.5 GB zip with per-person Fitbit, Apple Watch and other device exports. `scripts/download_data.py` fetches it and checks its SHA-256. The raw files are messy: some are empty, some are failed exports, some have malformed timestamps. `scripts/build_dataset.py` skips those and logs what it skipped.

The COVID-19 labels (84 positive people, 66 with a symptom onset date) come from the [PCovNet](https://github.com/farhanfuadabir/PCovNet) repository (Apache-2.0), which transcribed them from the paper's supplementary data. I could not get the original supplementary file, so these labels have not been checked against the source. They are in `data/labels/covid_positives.csv`; see `NOTICE`.

The study shifted all dates for privacy, which is why some dates are in 2027.

## Evaluation

A COVID-19 case counts as detected if an alert episode starts between 14 days before and 7 days after symptom onset (or the test date when onset is unknown). This window follows Mishra et al. (2020). A case is only counted if the person has at least 3 scored nights in that window, which leaves 64 of the 83 labeled cases. False alerts are alert episodes per 30 scored nights among people without a COVID-19 label. Each person is scored on their main device only.

There is also a chance baseline. For each operating point, the event date of each positive person is moved to other days at least 30 days away, and the hit rate is measured again. A detector that fires often enough will land in a 22-day window by luck, and the chance column shows how often that happens. The p-value compares the real number of detections with what those per-person chance rates would produce (a Poisson binomial tail).

### Cross-validation (main result)

Every participant is held out exactly once in a 5-fold split, stratified so each fold gets its share of cases. In each fold the isolation forest is refit and each detector's threshold is picked from the training folds alone, as the lowest threshold that stays within the false alert budget there. The held-out results from all five folds are then pooled, so all 64 eligible cases count. `scripts/cross_validate.py` does this.

Pooled held-out results, thresholds picked for 0.5 false alerts per 30 nights:

| Detector | Detected | Sensitivity (95% CI) | False alerts / 30 nights | Chance hit rate | p vs. chance | Median lead (days) |
|---|---|---|---|---|---|---|
| rule_delta (shipped) | 35 / 64 | 0.55 (0.42 to 0.67) | 0.49 | 0.37 | 0.001 | 1 |
| rhr_z | 32 / 64 | 0.50 (0.38 to 0.63) | 0.49 | 0.30 | < 0.001 | 2 |
| cusum | 28 / 64 | 0.44 (0.31 to 0.55) | 0.48 | 0.29 | 0.011 | 1.5 |
| multi_z | 31 / 64 | 0.48 (0.36 to 0.61) | 0.49 | 0.31 | 0.003 | 1 |
| iforest | 31 / 64 | 0.48 (0.36 to 0.61) | 0.49 | 0.23 | < 0.001 | -1 |
| fixed 4 bpm rule, no tuning | 47 / 64 | 0.73 (0.63 to 0.84) | 1.34 | | | 6 |

At 0.25 false alerts per 30 nights, sensitivity falls to between 0.28 (cusum) and 0.39 (rule_delta and iforest), with chance rates of 0.12 to 0.18. Everything is in `results/cv_metrics.json`.

![Cross-validated sensitivity against chance](results/figures/cv_sensitivity.png)

What this shows:

Every detector beats chance at both budgets. The shipped rule's interval (0.42 to 0.67) now sits fully above its chance rate of 0.37, which was not true on the single test split below.

The detectors are still hard to tell apart. Their intervals overlap almost completely, so the ranking between them is not settled by this data. The isolation forest has the lowest chance rate, so its detections are the least likely to be luck, but it does not catch more cases.

The numbers hold up when the folds are reshuffled. Over five different fold assignments, the shipped rule's sensitivity at 0.5 false alerts per 30 nights stayed at 0.547 every time, and the other detectors moved by about 0.03 or less (`results/cv_repeats.csv`). The thresholds picked in each fold were also stable: 6.8 to 7.2 bpm for the shipped rule, against the 7.0 bpm it ships with.

One caveat: the 3-night smoothing and 28-day baseline were picked on the dev half before this was run, and they stay fixed here. People from the dev half are in the cross-validation folds, so those two settings saw some of the cases they are now scored on.

### Trying a stronger detector

I then tested whether combining detectors, or training a model on the labels, beats the simple rule. Every candidate went through the same cross-validation, with thresholds picked on the training folds:

- Agreement: each detector's score is turned into a percentile against training-fold people without a label. `and_rule_iforest` and `and_rule_rhrz` alert only when both detectors are high (the lower of the two percentiles), and `vote_all` averages all five.
- Trained models: a logistic regression and a gradient boosted tree classifier, fit on per-night features and all five detector scores. Nights from 14 days before to 7 days after a case's event are labelled positive, nights within 30 days of that window are left out, and every other night is negative. Thresholds come from inner 4-fold out-of-fold scores, so the training people are never scored by a model that saw their own nights.

| Detector | 0.25 false alerts / 30 nights | Chance | 0.5 false alerts / 30 nights | Chance |
|---|---|---|---|---|
| rule_delta (shipped) | 25 / 64 (0.39) | 0.18 | 35 / 64 (0.55) | 0.37 |
| and_rule_iforest | 26 / 64 (0.41) | 0.14 | 31 / 64 (0.48) | 0.30 |
| and_rule_rhrz | 28 / 64 (0.44) | 0.18 | 33 / 64 (0.52) | 0.33 |
| vote_all | 26 / 64 (0.41) | 0.14 | 33 / 64 (0.52) | 0.30 |
| logistic regression | 21 / 62 (0.34) | 0.10 | 30 / 62 (0.48) | 0.24 |
| gradient boosted trees | 25 / 62 (0.40) | 0.13 | 35 / 62 (0.56) | 0.30 |

The trained models score slightly fewer nights, which leaves two cases without enough scored nights near the event to count, so they are judged on 62.

None of them is clearly better. On the 62 cases every method could score, the best candidate at each budget catches at most three more cases than the rule (`and_rule_rhrz` at 0.25, 27 against 24) or one more (boosted trees at 0.5, 35 against 34). They also trade cases rather than adding them: boosted trees catch 8 cases the rule misses and miss 7 that it catches. Differences that small are well inside the noise for 62 cases. The boosted trees are also the least stable: over five fold assignments their sensitivity at 0.5 false alerts per 30 nights ranged from 0.50 to 0.61 (mean 0.56), while the rule stayed at 0.547 every time. The logistic regression does worse than the rule at both budgets.

The trained models do have lower chance rates, so a larger share of their detections is beyond luck (about 18 of 35 for boosted trees against 13 of 35 for the rule at 0.5). That is a real but modest gain, and it costs a trained model that has to be refit and monitored. The service keeps the simple rule. These numbers are in `results/cv_metrics.json`, `results/cv_positives.csv` and `results/cv_repeats.csv`.

### First dev/test split

Before the cross-validation, people were split about 50/50 into dev and test by hashing their ID. Thresholds, smoothing, baseline length and the detector to ship were all chosen on dev, and the test half was scored once at the end. Test results at 0.5 false alerts per 30 nights (29 eligible cases, 957 people without a label):

| Detector | Detected | Sensitivity (95% CI) | False alerts / 30 nights | Chance hit rate | Median lead (days) |
|---|---|---|---|---|---|
| rule_delta (shipped) | 14 / 29 | 0.48 (0.31 to 0.66) | 0.50 | 0.35 | 2 |
| rhr_z | 16 / 29 | 0.55 (0.38 to 0.72) | 0.49 | 0.36 | 1.5 |
| cusum | 13 / 29 | 0.45 (0.28 to 0.62) | 0.44 | 0.35 | 0 |
| multi_z | 13 / 29 | 0.45 (0.28 to 0.62) | 0.48 | 0.35 | 1 |
| iforest | 14 / 29 | 0.48 (0.31 to 0.66) | 0.47 | 0.23 | 1 |
| fixed 4 bpm rule, no tuning | 21 / 29 | 0.72 (0.55 to 0.90) | 1.32 | | 3 |

With only 29 cases the intervals were wide, and the shipped rule's lower bound (0.31) was below its chance rate (0.35). That is what the cross-validation above was run to settle. I added the chance analysis after seeing these test numbers and did not change which detector was shipped because of it. Full operating points are in `results/metrics.json` and the curves are in `results/curves.csv`.

![Detection against false alerts on the test split](results/figures/operating_curves.png)

### Other observations

The fixed 4 bpm rule catches the most cases, but at nearly three times the false alert rate. Comparing it to the others at its own operating point is not a fair fight, which is why the tuned thresholds exist.

The typical case rises only about 2 bpm around onset, and the threshold is 7 bpm. Most detections come from the minority of people with a strong response.

![Night resting HR around onset for test cases](results/figures/score_around_onset.png)

Apple Watch coverage is the weakest part. On the test split, 11 of the 19 non-Fitbit cases could not be scored at all, mostly because the watch was not worn at night. Among the 8 that could be scored, 4 were detected, which matches Fitbit, but 8 is too few to say much.

### Choices made on dev

Smoothing length and baseline length were picked from a small grid on dev only (`results/ablation_dev.csv`, mean sensitivity over false alert budgets from 0.1 to 1.0):

| Smoothing nights | Baseline days | rule_delta | rhr_z | cusum | multi_z | iforest |
|---|---|---|---|---|---|---|
| 1 | 28 | 0.474 | 0.368 | 0.412 | 0.481 | 0.469 |
| 2 | 28 | 0.534 | 0.418 | 0.395 | 0.523 | 0.504 |
| 3 | 28 | 0.568 | 0.435 | 0.376 | 0.510 | 0.513 |
| 3 | 56 | 0.564 | 0.459 | 0.373 | 0.544 | 0.487 |

Three nights of smoothing helped every detector except CUSUM, which already accumulates over time. A 56-day baseline was not clearly better, so the shorter one was kept because it adapts faster to a new device. rule_delta had the best dev score, so it is the one the service uses.

## Drift monitoring

The service stores a reference distribution for each input feature, built from dev-split Fitbit nights. `GET /v1/drift` compares recent days against it with the population stability index (PSI) and a KS statistic. PSI above 0.1 is reported as a warning and above 0.25 as an alert.

To check that this catches something real, I ran it on held-out nights. Held-out Fitbit nights look like the reference (every PSI at or below 0.011). Apple Watch and other devices are very different on the raw inputs: resting minutes per night has a PSI of 7.0 and the sampling gap 3.1, because those devices sample heart rate much less often. The personal z-scores barely move (PSI at or below 0.01), which is the reason the detectors work on per-person baselines in the first place.

![Drift by device](results/figures/drift_by_device.png)

The drift check pools whoever has sent data recently. With a single user it will usually report drift, because one person is not a population. It is meant for a service with many users.

## Running it

With Docker:

```bash
docker build -t wearable-anomaly .
docker run -d -p 8000:8000 -v anomaly-data:/data wearable-anomaly
python scripts/replay.py --url http://localhost:8000 --file examples/test_participant.json
```

Or use the published image instead of building it:

```bash
docker run -d -p 8000:8000 -v anomaly-data:/data ghcr.io/animesh352/wearable-anomaly-service:latest
```

The replay sends 116 days from one held-out test participant (an Apple Watch user) one night at a time. Alerts start three nights after the reported symptom onset.

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Liveness, model version and detector |
| POST | /v1/users/{user_id}/days | One day of raw heart rate and step samples; returns that night's score |
| POST | /v1/users/{user_id}/summaries | Up to 1,000 precomputed daily summaries; returns a score per day |
| GET | /v1/users/{user_id}/scores | Recent scores for a user |
| DELETE | /v1/users/{user_id} | Remove everything stored for a user |
| GET | /v1/drift | Drift report for recent days |
| GET | /metrics | Prometheus metrics: requests, latency, nights scored, alerts, drift PSI |

Interactive docs are at `http://localhost:8000/docs` once it is running.

Example with raw samples:

```bash
curl -X POST localhost:8000/v1/users/demo/days \
  -H 'Content-Type: application/json' \
  -d '{"date": "2025-03-02",
       "heart_rate": [{"timestamp": "2025-03-02T02:00:00", "bpm": 58}],
       "steps": [{"timestamp": "2025-03-02T09:00:00", "steps": 40}]}'
```

The response says whether the night was scored, whether the baseline is ready, the score, the threshold, and whether it is an alert.

## Monitoring dashboard

`docker compose up` starts the service with Prometheus and Grafana next to it:

```bash
docker compose up -d --build
docker compose --profile demo up -d demo      # optional: replays the example for three users in a loop
```

| Service | URL | What it is |
|---|---|---|
| api | http://localhost:8000 | the scoring service |
| prometheus | http://localhost:9090 | scrapes `/metrics` every 15 seconds and evaluates the alert rules |
| grafana | http://localhost:3000 | the dashboard below, provisioned on startup, read-only without a login |

![Grafana dashboard while the demo replay runs](docs/dashboard.png)

The service exposes request counts and latency by route, nights scored, alerts raised, the number of users, the live threshold and detector, and a PSI value per input feature. Drift is recomputed at most once a minute when Prometheus scrapes, so scraping stays cheap.

`monitoring/alerts.yml` defines three Prometheus alerts:

| Alert | Fires when |
|---|---|
| InputDrift | any input feature has had PSI above 0.25 for 5 minutes |
| HighErrorRate | more than 5% of requests return a 5xx for 5 minutes |
| SlowScoring | p95 latency of the scoring routes is above 1 second for 10 minutes |

The screenshot above shows why the drift panel needs reading with care. The demo replays one participant's data under several user IDs, so the raw inputs look nothing like the training population and InputDrift goes off, while the per-person z-scores stay close to the reference. This is the same pattern as the device comparison above, and it is the expected result for a single person.

CI builds the stack on every push, replays the example participant through it, and checks that Prometheus is scraping the service and that Grafana has loaded the dashboard. On pushes to `main` it also publishes the image to the GitHub Container Registry as `ghcr.io/animesh352/wearable-anomaly-service`, tagged `latest` and with the commit SHA.

## Reproducing the results

```bash
pip install -e ".[data,dev]"
python scripts/download_data.py                 # 5.5 GB
python scripts/build_dataset.py --zip data/raw/COVID-19-Phase2-Wearables.zip \
    --out data/processed/daily_features.parquet
python scripts/run_experiment.py --features data/processed/daily_features.parquet \
    --labels data/labels/covid_positives.csv
python scripts/cross_validate.py
python scripts/drift_by_device.py
python scripts/make_figures.py
pytest
```

The experiment script writes `results/` and the model files in `models/`.

## Limits

- The labels are a third-party transcription and were not checked against the paper's own file.
- People without a COVID-19 label are not confirmed negatives. Some false alerts are probably real illness, stress or travel, which this data cannot separate.
- 64 eligible cases is still a small number. The detectors beat chance, but the differences between them are unresolved.
- The model only sees heart rate and steps. Sleep stages, skin temperature and respiratory rate, which newer devices record, would likely help.
- The service has no authentication. It is meant to sit behind something that does.

## Layout

```
src/wearable_anomaly/   features, detectors, evaluation, drift, and the FastAPI service
scripts/                download, dataset build, experiment, cross-validation, figures, replay
tests/                  unit tests and API tests (pytest)
models/                 shipped model card (model.json) and isolation forest
results/                metrics, curves, ablation, figures
data/labels/            COVID-19 labels (see NOTICE)
examples/               one held-out participant for the replay
monitoring/             Prometheus config, alert rules, Grafana dashboard and provisioning
docs/                   dashboard screenshot
docker-compose.yml      service, Prometheus and Grafana
```

## References

- Alavi A. et al. Real-time alerting system for COVID-19 and other stress events using wearable data. Nature Medicine 28, 175 to 184 (2022).
- Mishra T. et al. Pre-symptomatic detection of COVID-19 from smartwatch data. Nature Biomedical Engineering 4, 1208 to 1220 (2020).
- Abir F. F. et al. PCovNet: A presymptomatic COVID-19 detection framework using deep learning model using wearables data. Computers in Biology and Medicine (2022).

## License

MIT for the code. The labels file comes from PCovNet under Apache-2.0; see `NOTICE`.
