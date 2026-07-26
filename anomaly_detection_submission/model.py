"""
Detection pipeline
===================
Stage 1 (Baseline profiling): per-entity rolling statistical profile
   - mean/std of session duration, hour-of-day distribution, known
     resource set, known geo set, known device fingerprint.
   - This is the "what normal looks like" representation (deliverable 2).

Stage 2 (Sequence-aware features): windowed/session-derived features
   capture temporal & behavioral sequence signal without needing a
   trained deep sequence model in the time we have:
   - geo-velocity (km/hr implied by consecutive logins)
   - failed-auth burst rate in a rolling window
   - new-resource-ratio (fraction of resources never seen before for entity)
   - fingerprint mismatch flag
   - distinct-entity-per-ip in rolling window (credential stuffing signal)
   NOTE: architecture doc explains how this swaps for an LSTM/Transformer
   encoder in production (see report.md) - these engineered features are
   deliberately chosen to approximate what such a model would learn,
   so the pipeline is a legitimate stand-in under time constraints.

Stage 3 (Detection): IsolationForest (unsupervised, handles extreme
   class imbalance natively, no labels needed at train time -> also
   solves cold-start: new entities get scored the moment they have
   ANY feature vector, using population-level model + entity prior).

Stage 4 (Classification): rule-based attack-type resolver reads the
   SAME engineered features that drove the anomaly score, and maps
   the dominant signal to a taxonomy label. This doubles as the
   explainability layer (deliverable 4 + 5): the winning rule IS the
   human-readable reason.

Stage 5 (Evaluation): precision/recall by class, FPR at top-1% alert
   budget, per the evaluation criteria.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from math import radians, sin, cos, sqrt, atan2

pd.options.mode.chained_assignment = None

df = pd.read_csv("/home/claude/anomaly_project/access_logs.csv", parse_dates=["timestamp"])
df = df.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)

# ---------------------------------------------------------------
# Haversine distance for geo-velocity (impossible travel signal)
# ---------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = radians(lat2-lat1), radians(lon2-lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return R * 2*atan2(sqrt(a), sqrt(1-a))

# ---------------------------------------------------------------
# Build per-entity historical baseline (Stage 1) -- computed as of
# EACH event using only prior history, to avoid leakage and to
# naturally support cold-start (empty history = high uncertainty).
# ---------------------------------------------------------------
feat_rows = []
history = {}   # entity_id -> dict(resources=set, macs=set, os=set, geos=set, durations=list, hours=list)
ip_entity_window = {}  # rolling (last 10 min) ip -> set(entity_id) for credential stuffing
fail_window = {}        # (entity_id) -> list of recent failed timestamps for brute force

for idx, row in df.iterrows():
    eid = row.entity_id
    h = history.setdefault(eid, {"resources": set(), "macs": set(), "os": set(),
                                   "geo": None, "durations": [], "hours": [], "last_ts": None, "last_geo": None})

    is_cold_start = len(h["durations"]) < 3  # fewer than 3 prior events = cold start

    # --- new-resource ratio ---
    new_resource = 1 if row.resource_accessed not in h["resources"] else 0

    # --- fingerprint mismatch ---
    fp_mismatch = 1 if (h["macs"] and row.device_mac not in h["macs"]) else 0

    # --- session duration z-score vs personal baseline ---
    if len(h["durations"]) >= 3:
        mu, sd = np.mean(h["durations"]), np.std(h["durations"]) + 1e-6
        dur_z = abs(row.session_duration_min - mu) / sd
    else:
        dur_z = 0.0  # unknown -> neutral, population model will still catch outliers

    # --- hour-of-day deviation ---
    hr = row.timestamp.hour
    if len(h["hours"]) >= 3:
        hr_mu = np.mean(h["hours"])
        hr_dev = min(abs(hr - hr_mu), 24 - abs(hr - hr_mu))
    else:
        hr_dev = 0.0

    # --- geo velocity (km/h) vs last known location ---
    geo_velocity = 0.0
    if h["last_ts"] is not None and h["last_geo"] is not None:
        dt_hr = max((row.timestamp - h["last_ts"]).total_seconds() / 3600, 1/60)
        dist = haversine(h["last_geo"][0], h["last_geo"][1], row.geo_lat, row.geo_lon)
        geo_velocity = dist / dt_hr

    # --- failed-auth burst rate (brute force signal), 5 min rolling window ---
    fw = fail_window.setdefault(eid, [])
    fw[:] = [t for t in fw if (row.timestamp - t).total_seconds() <= 300]
    if not row.auth_success:
        fw.append(row.timestamp)
    fail_burst = len(fw)

    # --- distinct entities per source IP, 10 min window (credential stuffing) ---
    iw = ip_entity_window.setdefault(row.source_ip, [])
    iw[:] = [(t, e) for t, e in iw if (row.timestamp - t).total_seconds() <= 600]
    iw.append((row.timestamp, eid))
    distinct_entities_per_ip = len(set(e for _, e in iw))

    feat_rows.append({
        "idx": idx, "entity_id": eid, "entity_type": row.entity_type, "timestamp": row.timestamp,
        "new_resource": new_resource, "fp_mismatch": fp_mismatch, "dur_z": dur_z, "hr_dev": hr_dev,
        "geo_velocity": geo_velocity, "fail_burst": fail_burst,
        "distinct_entities_per_ip": distinct_entities_per_ip,
        "auth_success": row.auth_success, "is_cold_start": is_cold_start,
        "resource_accessed": row.resource_accessed, "source_ip": row.source_ip,
        "device_mac": row.device_mac, "device_os": row.device_os,
        "label": row.label
    })

    # update history AFTER computing features (no leakage)
    h["resources"].add(row.resource_accessed)
    h["macs"].add(row.device_mac)
    h["os"].add(row.device_os)
    h["durations"].append(row.session_duration_min)
    h["hours"].append(hr)
    h["last_ts"] = row.timestamp
    h["last_geo"] = (row.geo_lat, row.geo_lon)

feat_df = pd.DataFrame(feat_rows)
print(f"Feature matrix built: {feat_df.shape}")

# ---------------------------------------------------------------
# Stage 3: Isolation Forest (unsupervised) on engineered features
# ---------------------------------------------------------------
FEATURES = ["new_resource", "fp_mismatch", "dur_z", "hr_dev", "geo_velocity",
            "fail_burst", "distinct_entities_per_ip"]
X = feat_df[FEATURES].fillna(0).values

iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=42, n_jobs=-1)
iso.fit(X)
raw_score = -iso.score_samples(X)  # higher = more anomalous
feat_df["risk_score"] = (raw_score - raw_score.min()) / (raw_score.max() - raw_score.min()) * 100

# cold-start entities: blend with a slightly elevated baseline (uncertainty premium)
# so they don't get silently trusted, but aren't auto-flagged either.
feat_df.loc[feat_df.is_cold_start, "risk_score"] = feat_df.loc[feat_df.is_cold_start, "risk_score"] * 0.7 + 15

# ---------------------------------------------------------------
# Stage 4: Rule-based classification + explainability
# (the same signals used for scoring double as the "why")
# ---------------------------------------------------------------
def classify_and_explain(r):
    reasons = []
    label = "benign"
    if r.fail_burst >= 5 and r.distinct_entities_per_ip <= 2:
        label = "brute_force"; reasons.append(f"{r.fail_burst} failed auths in 5 min from one source")
    elif r.distinct_entities_per_ip >= 8:
        label = "credential_stuffing"; reasons.append(f"{r.distinct_entities_per_ip} distinct entities from one IP in 10 min")
    elif r.geo_velocity >= 800:
        label = "impossible_travel"; reasons.append(f"implied travel speed {r.geo_velocity:.0f} km/h")
    elif r.fp_mismatch == 1 and r.entity_type == "edge_device":
        label = "device_spoofing"; reasons.append("device fingerprint (MAC/OS) does not match history")
    elif r.new_resource == 1 and r.hr_dev > 6 and r.dur_z > 1.5:
        label = "lateral_movement"; reasons.append("new resource + off-baseline hour + abnormal session length")
    elif r.new_resource == 1 and (r.hr_dev > 8):
        label = "low_slow_exfil"; reasons.append("off-hours access to a resource never touched before")
    elif r.new_resource == 1 and r.risk_score > 40:
        label = "insider_drift"; reasons.append("gradual expansion into new resource footprint (low-confidence, review)")
    elif r.risk_score > 60:
        label = "unclassified_anomaly"; reasons.append("high composite deviation, no single dominant rule matched")

    if r.is_cold_start:
        reasons.append("entity has < 3 prior events (cold start - limited history)")
    if not reasons:
        reasons.append("within normal behavioral bounds")
    return pd.Series({"predicted_type": label, "reason": "; ".join(reasons)})

expl = feat_df.apply(classify_and_explain, axis=1)
feat_df = pd.concat([feat_df, expl], axis=1)
feat_df["alert"] = feat_df["predicted_type"] != "benign"

feat_df.to_csv("/home/claude/anomaly_project/scored_events.csv", index=False)
print("Saved scored_events.csv")
print(feat_df["predicted_type"].value_counts())

# ---------------------------------------------------------------
# Stage 5: Evaluation
# ---------------------------------------------------------------
gt_anomaly = feat_df["label"] != "normal"
pred_anomaly = feat_df["alert"]

TP = ((gt_anomaly) & (pred_anomaly)).sum()
FN = ((gt_anomaly) & (~pred_anomaly)).sum()
FP = ((~gt_anomaly) & (pred_anomaly)).sum()
TN = ((~gt_anomaly) & (~pred_anomaly)).sum()
precision = TP / (TP+FP+1e-9)
recall = TP / (TP+FN+1e-9)
f1 = 2*precision*recall/(precision+recall+1e-9)

# FPR at top-1% alert budget (rank by risk_score)
budget = int(len(feat_df)*0.01)
top1 = feat_df.nlargest(budget, "risk_score")
fpr_top1 = (top1["label"] == "normal").mean()

print(f"\n=== EVALUATION ===")
print(f"Overall: Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}")
print(f"Top-1% alert budget ({budget} events): False Positive Rate = {fpr_top1:.3f}")
print(f"Top-1% capture rate of TRUE anomalies: {(top1['label']!='normal').sum()} / {gt_anomaly.sum()} = {(top1['label']!='normal').sum()/gt_anomaly.sum():.3f}")

# classification accuracy on TRUE positives only (did we get the TYPE right?)
tp_rows = feat_df[gt_anomaly & pred_anomaly]
type_map = {"brute_force":"brute_force","impossible_travel":"impossible_travel",
            "credential_stuffing":"credential_stuffing","lateral_movement":"lateral_movement",
            "device_spoofing":"device_spoofing","low_slow_exfil":"low_slow_exfil","insider_drift":"insider_drift"}
correct_type = (tp_rows["label"].map(type_map) == tp_rows["predicted_type"]).sum()
print(f"Anomaly-TYPE classification accuracy (given correctly detected): {correct_type}/{len(tp_rows)} = {correct_type/max(len(tp_rows),1):.3f}")
