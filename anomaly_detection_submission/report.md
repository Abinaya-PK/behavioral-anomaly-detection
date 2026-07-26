# AI-Powered Behavioral Anomaly Detection for Cybersecurity
### Hackathon Submission — Report

## 1. Problem Framing
We treat every access event as a point in a per-entity behavioral time series. Rather than
matching known signatures, the system learns each entity's (user / service account / edge
device) "normal envelope" and scores deviations, so it generalizes to novel attack variants.

## 2. Synthetic Data Generator (`generate_data.py`)
- **Population**: 120 users, 20 service accounts, 10 edge devices, 45-day window.
- **Baseline behavior**: each entity gets a fixed home geo, preferred work-hour window,
  a subset of a 60-item resource pool, an auth method, and a device fingerprint (OS + MAC).
  Sessions are sampled around these with Gaussian noise (Poisson session counts, normal
  duration/hour distributions) to create realistic per-entity habits.
- **Injected attacks** (~2.5% of ~37K total events, within the specified 0.5–3% range):
  brute force, impossible travel, credential stuffing, lateral movement, device spoofing,
  low-and-slow exfiltration, and insider drift (kept intentionally ambiguous as an edge case
  for false-positive tuning, per the brief).
- Ground-truth `label` is generated but **excluded from all model inputs** — used only in
  the evaluation stage, to honestly simulate an inference-time blind system.

## 3. Modeling Architecture

### Stage 1 — Baseline profiling (per-entity)
For every entity we maintain a running (causal, no-lookahead) profile: known resource set,
known device fingerprints, mean/std of session duration, and mean hour-of-day. This is the
literal "what normal looks like" representation (Deliverable 2).

### Stage 2 — Behavioral/sequence-derived features
Because training a full LSTM/Transformer sequence encoder needs GPU time and hours we don't
have, we engineered features that approximate what such an encoder would learn from
sequences, computed causally (only from an entity's history up to that event):
- `geo_velocity` — implied km/h between consecutive logins (impossible travel)
- `fail_burst` — failed auths in a rolling 5-min window (brute force)
- `distinct_entities_per_ip` — rolling 10-min window (credential stuffing)
- `new_resource` — is this resource new to the entity (lateral movement / exfil / drift)
- `fp_mismatch` — device fingerprint differs from history (spoofing)
- `dur_z`, `hr_dev` — deviation from personal session-length / time-of-day baseline

**Path to production**: these hand-engineered features are a deliberate, time-boxed stand-in.
In a production build, Stage 2 becomes a GRU/Transformer sequence encoder trained on
per-entity event sequences (windowed, e.g. last 20 events), which would learn richer,
non-linear temporal signal (e.g. subtle sequence-order anomalies in `command_sequence`)
that hand-crafted features miss. A graph-based layer (entity–resource bipartite graph,
GNN embeddings) is the natural next step for lateral-movement detection specifically, since
it captures *breadth and novelty of access relative to the whole entity population*, not
just one entity's own history.

### Stage 3 — Detection: Isolation Forest
Chosen because it is **unsupervised** (no need for labeled attacks at train time — directly
addresses extreme class imbalance since it doesn't require balancing/oversampling a rare
class), trains in seconds on tens of thousands of events, and produces a continuous,
rankable anomaly score suitable for a risk-based alert budget.

### Stage 4 — Anomaly-type classification + explainability (combined)
Rather than a separate black-box multiclass classifier, we route the anomaly score through a
transparent rule engine that inspects the *same* features driving the score and maps the
dominant signal to the attack taxonomy. This directly satisfies both Deliverable 4
(classification) and Deliverable 5 (explainability) with one component: **the winning rule
is the human-readable reason**, e.g. *"5 failed auths in 5 min from one source"* or
*"implied travel speed 1400 km/h"*. This is intentionally more auditable for a SOC analyst
than SHAP values on a black-box model, though SHAP/LIME is noted below as a natural upgrade
path for the unclassified-anomaly bucket.

### Cold-start handling
Entities with fewer than 3 prior events get a blended score: `0.7 × population-model score
+ uncertainty premium`. This avoids two failure modes: silently trusting a brand-new,
unvetted identity, and drowning analysts in false alerts for every legitimately new hire or
device on day one. The dashboard also flags cold-start explicitly in the `reason` field.

### Concept drift handling
Because per-entity baselines are recomputed causally and continuously (running mean/std,
running resource set), an entity's profile evolves as new legitimate behavior accumulates —
a new normal login time or added resource simply shifts the entity's own baseline over the
following events rather than being permanently flagged. The `insider_drift` rule is
deliberately kept low-confidence/"review" rather than auto-blocking, matching the brief's
note that this pattern is an ambiguous edge case for FP tuning. In production this would be
paired with a sliding/decaying window (e.g. exponential decay on older events) so drift
adapts within days, not accumulates over the entity's entire lifetime.

## 4. Results (this run, seed=42)
| Metric | Value |
|---|---|
| Total events | 37,299 |
| True anomaly rate | 2.46% |
| Overall recall | 86.5% |
| Overall precision | 48.6% |
| Overall F1 | 0.62 |
| **False positive rate at top-1% alert budget** | **0.3%** |
| True-anomaly capture rate within top-1% budget | 40.4% |
| Anomaly-type accuracy (given correctly flagged) | 56.0% |

**Reading these numbers**: precision is intentionally moderate — the rule thresholds favor
recall so rare attack types aren't missed, and the risk-ranked top-1% view is what an analyst
actually works from (that queue has a 0.3% FPR, i.e. very clean). Type-classification
accuracy (56%) is the weakest link and honestly reported as a limitation below — brute force,
impossible travel, and device spoofing have distinctive single-feature signatures and
classify well; lateral movement, low-and-slow exfil, and insider drift overlap in feature
space (all show as "new resource + off-baseline") and are frequently confused with each
other, which a trained sequence classifier would resolve better than static rules.

## 5. System Design & Streaming Feasibility
- Feature computation (Stage 1+2) is **stateful but streaming-compatible**: each event only
  needs the entity's current running profile (small, O(entities) memory), not a full replay
  of history — this maps directly onto a stream processor (e.g. Kafka + Flink/Spark
  Structured Streaming) keyed by `entity_id`, updating profile state incrementally.
- Isolation Forest inference is O(log n) per event and sub-millisecond — trivially real-time.
  The forest itself is retrained periodically offline (e.g. nightly) on a rolling window,
  not per-event, keeping it adaptive to drift without live retraining cost.
- Rule-based classification is O(1) per event.
- This design scales horizontally by sharding on `entity_id` across stream-processing
  partitions.

## 6. Known Limitations & Honest Assumptions
1. **Rule-based classifier is a time-boxed substitute for a trained sequence classifier.**
   It's transparent and fast to build, but its ~56% type accuracy on overlapping attack
   patterns is a real ceiling; a GRU/Transformer trained on labeled sequences (once enough
   labeled incidents accumulate) would likely outperform it, at the cost of interpretability
   unless paired with SHAP/attention-weight explanations.
2. **Synthetic data is simpler than real traffic** — no legitimate VPN/proxy geo noise, no
   multi-device-per-user overlap, no seasonal patterns (e.g. month-end batch jobs for
   service accounts). Real deployment needs a calibration pass against real log samples.
2b. **Command-sequence field is underused** — currently only a light feature; a
   sequence model (n-gram or embedding-based) over `command_sequence` would materially help
   lateral-movement and privileged-session anomaly detection.
3. **Threshold tuning (contamination=3%, fail_burst≥5, geo_velocity≥800km/h, etc.) is
   manually set from the generator's own injection parameters** — in production these need
   calibration against real base rates and a labeled validation set, not the same
   distribution used to generate training data.
4. **No adversarial robustness testing** — an attacker aware of the rules (e.g. spacing
   brute-force attempts >5min apart) could evade thresholds; a learned model with broader
   feature coverage is more evasion-resistant than fixed rules.
5. **Insider drift is intentionally left low-confidence** per the brief; this is a genuine
   open research problem (distinguishing legitimate role change from compromise) rather than
   something we claim to have solved.

## 7. Deliverables Map
| # | Deliverable | File |
|---|---|---|
| 1 | Synthetic data generator | `generate_data.py` → `access_logs.csv` |
| 2 | Baseline profiling model | `model.py` Stage 1 (per-entity running profile) |
| 3 | Detection model | `model.py` Stage 3 (Isolation Forest) |
| 4 | Anomaly classification | `model.py` Stage 4 (rule engine) |
| 5 | Explainability layer | `model.py` `reason` field, per-alert |
| 6 | Analyst dashboard | `dashboard.py` (Streamlit) |
| 7 | This report | `report.md` |

## 8. How to Run
```bash
pip install faker pandas numpy scikit-learn streamlit plotly
python generate_data.py     # -> access_logs.csv
python model.py             # -> scored_events.csv + printed metrics
streamlit run dashboard.py  # -> analyst console at localhost:8501
```
