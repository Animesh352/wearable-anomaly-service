# wearable-anomaly-service

[![CI](https://github.com/Animesh352/wearable-anomaly-service/actions/workflows/ci.yml/badge.svg)](https://github.com/Animesh352/wearable-anomaly-service/actions/workflows/ci.yml)

A small service that watches a person's overnight resting heart rate from a smartwatch and flags nights that look unusual for that person. It is trained and evaluated on the public Stanford COVID-19 Wearables data (about 2,000 people, 249k person-days), packaged as a FastAPI app in Docker, and checks its own inputs for drift.

The main finding is a plain one. A simple overnight rule (heart rate several bpm above the person's long-run median) does as well as a robust z-score, CUSUM, and an isolation forest once they are all held to the same false alert rate. At about one false alert every two months, each detector catches roughly half of the held-out COVID-19 cases, and the confidence intervals overlap almost completely. That is close to what the published work on this data reports, and it is the honest ceiling for this kind of signal. The service ships the simple rule.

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
    I --> J[/metrics]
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

People are split about 50/50 into dev and test by hashing their ID, so every night from one person lands on the same side. Each person is scored on their main device only. Everything (thresholds, smoothing length, baseline length, which detector to ship) was chosen on dev. The test split was scored once at the end.

A COVID-19 case counts as detected if an alert episode starts between 14 days before and 7 days after symptom onset (or the test date when onset is unknown). This window follows Mishra et al. (2020). A case is only counted if the person has at least 3 scored nights in that window. False alerts are alert episodes per 30 scored nights among people without a COVID-19 label. Thresholds are set on dev to hit a false alert budget, then applied unchanged to test.

There is also a chance baseline. For each operating point, the event date of each positive person is moved to other days at least 30 days away, and the hit rate is measured again. If a detector fires often enough, it will land in a 22-day window by luck, and this column shows how often that happens.

Test split, threshold picked on dev for 0.5 false alerts per 30 nights (29 eligible cases, 957 people without a label):

| Detector | Detected | Sensitivity (95% CI) | False alerts / 30 nights | Chance hit rate | Median lead (days) |
|---|---|---|---|---|---|
| rule_delta (shipped) | 14 / 29 | 0.48 (0.31 to 0.66) | 0.50 | 0.35 | 2 |
| rhr_z | 16 / 29 | 0.55 (0.38 to 0.72) | 0.49 | 0.36 | 1.5 |
| cusum | 13 / 29 | 0.45 (0.28 to 0.62) | 0.44 | 0.35 | 0 |
| multi_z | 13 / 29 | 0.45 (0.28 to 0.62) | 0.48 | 0.35 | 1 |
| iforest | 14 / 29 | 0.48 (0.31 to 0.66) | 0.47 | 0.23 | 1 |
| fixed 4 bpm rule, no tuning | 21 / 29 | 0.72 (0.55 to 0.90) | 1.32 | | 3 |

At a tighter budget of 0.25 false alerts per 30 nights, test sensitivity drops to 0.28 to 0.41 for every detector. All operating points are in `results/metrics.json` and the full curves are in `results/curves.csv`.

![Detection against false alerts on the test split](results/figures/operating_curves.png)

A few things stand out.

The detectors are hard to tell apart. With 29 cases, a difference of two or three detections is well inside the noise. rhr_z did best on test, but it was the weakest of the four non-CUSUM detectors on dev, which is a good reminder of how small the sample is.

Chance accounts for a lot. A detector firing at 0.5 episodes per 30 nights hits a random 22-day window about a third of the time. Against that, roughly 0.48 is a real but modest signal. The isolation forest has the lowest chance rate of the five, so its result is the least likely to be luck. I added the chance analysis after seeing the first test numbers and did not change which detector was shipped because of it.

The fixed 4 bpm rule catches the most cases, but at nearly three times the false alert rate. Comparing it to the others at its own operating point is not a fair fight, which is why the tuned thresholds exist.

The typical case rises only about 2 bpm around onset, and the threshold is 7 bpm. Most detections come from the minority of people with a strong response.

![Night resting HR around onset for test cases](results/figures/score_around_onset.png)

Apple Watch coverage is the weakest part. Eleven of the 19 non-Fitbit test cases could not be scored at all, mostly because the watch was not worn at night. Among the 8 that could be scored, 4 were detected, which matches Fitbit, but 8 is too few to say much.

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
| GET | /metrics | Prometheus text format: request counts, latency, drift PSI |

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

## Reproducing the results

```bash
pip install -e ".[data,dev]"
python scripts/download_data.py                 # 5.5 GB
python scripts/build_dataset.py --zip data/raw/COVID-19-Phase2-Wearables.zip \
    --out data/processed/daily_features.parquet
python scripts/run_experiment.py --features data/processed/daily_features.parquet \
    --labels data/labels/covid_positives.csv
python scripts/drift_by_device.py
python scripts/make_figures.py
pytest
```

The experiment script writes `results/` and the model files in `models/`.

## Limits

- The labels are a third-party transcription and were not checked against the paper's own file.
- People without a COVID-19 label are not confirmed negatives. Some false alerts are probably real illness, stress or travel, which this data cannot separate.
- 29 eligible test cases is a small number. Treat differences between detectors as unresolved.
- The model only sees heart rate and steps. Sleep stages, skin temperature and respiratory rate, which newer devices record, would likely help.
- The service has no authentication. It is meant to sit behind something that does.

## Layout

```
src/wearable_anomaly/   features, detectors, evaluation, drift, and the FastAPI service
scripts/                download, dataset build, experiment, figures, replay
tests/                  unit tests and API tests (pytest)
models/                 shipped model card (model.json) and isolation forest
results/                metrics, curves, ablation, figures
data/labels/            COVID-19 labels (see NOTICE)
examples/               one held-out participant for the replay
```

## References

- Alavi A. et al. Real-time alerting system for COVID-19 and other stress events using wearable data. Nature Medicine 28, 175 to 184 (2022).
- Mishra T. et al. Pre-symptomatic detection of COVID-19 from smartwatch data. Nature Biomedical Engineering 4, 1208 to 1220 (2020).
- Abir F. F. et al. PCovNet: A presymptomatic COVID-19 detection framework using deep learning model using wearables data. Computers in Biology and Medicine (2022).

## License

MIT for the code. The labels file comes from PCovNet under Apache-2.0; see `NOTICE`.
