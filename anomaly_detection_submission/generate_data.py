"""
Synthetic Access-Log Generator for Behavioral Anomaly Detection
=================================================================
Generates per-entity "normal" behavioral baselines, then injects
labeled attack patterns at controlled rates.

Documented assumptions:
- 150 entities (120 users, 20 service_accounts, 10 edge_devices)
- 45-day observation window
- Each user/device has a stable "home" geo, preferred hours, and a
  typical resource set (sampled from a larger resource pool) - this
  is the behavioral fingerprint the model must learn.
- Attack injection rate: ~2% of total sessions (within the 0.5-3% brief)
- Ground truth label is retained in a separate column, dropped before
  model training/inference and only used for evaluation.
"""

import numpy as np
import pandas as pd
from faker import Faker
import random
from datetime import datetime, timedelta

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

N_USERS = 120
N_SERVICE = 20
N_DEVICES = 10
DAYS = 45
START = datetime(2026, 6, 1)

AUTH_METHODS = ["password", "token", "certificate", "biometric"]
RESOURCE_POOL = [f"resource_{i}" for i in range(60)]
GEO_POOL = [(fake.city(), round(np.random.uniform(-90,90),2), round(np.random.uniform(-180,180),2)) for _ in range(40)]
OS_POOL = ["Windows11", "Ubuntu22", "macOS14", "FirmwareA_2.1", "FirmwareB_1.4"]

def rand_mac():
    return ":".join([f"{random.randint(0,255):02x}" for _ in range(6)])

def rand_ip():
    return fake.ipv4_public()

# ---------------------------------------------------------------
# 1. Build per-entity behavioral profiles ("what normal looks like")
# ---------------------------------------------------------------
entities = []
for i in range(N_USERS):
    entities.append({
        "entity_id": f"user_{i:03d}", "entity_type": "user",
        "home_geo": random.choice(GEO_POOL),
        "work_hours": (random.randint(6,9), random.randint(16,20)),
        "resources": random.sample(RESOURCE_POOL, k=random.randint(3,8)),
        "auth": random.choice(AUTH_METHODS),
        "os": random.choice(OS_POOL[:3]),
        "mac": rand_mac(),
        "avg_session_min": np.random.uniform(5,60),
    })
for i in range(N_SERVICE):
    entities.append({
        "entity_id": f"svc_{i:03d}", "entity_type": "service_account",
        "home_geo": random.choice(GEO_POOL),
        "work_hours": (0,23),  # runs continuously
        "resources": random.sample(RESOURCE_POOL, k=random.randint(2,5)),
        "auth": "token",
        "os": "Linux-Server",
        "mac": rand_mac(),
        "avg_session_min": np.random.uniform(1,10),
    })
for i in range(N_DEVICES):
    entities.append({
        "entity_id": f"dev_{i:03d}", "entity_type": "edge_device",
        "home_geo": random.choice(GEO_POOL),
        "work_hours": (0,23),
        "resources": random.sample(RESOURCE_POOL, k=random.randint(1,3)),
        "auth": "certificate",
        "os": random.choice(OS_POOL[3:]),
        "mac": rand_mac(),
        "avg_session_min": np.random.uniform(0.5,5),
    })

profile = {e["entity_id"]: e for e in entities}

# ---------------------------------------------------------------
# 2. Generate benign baseline sessions (with noise)
# ---------------------------------------------------------------
rows = []
def add_row(entity_id, ts, ip, geo, resource, auth, dur, cmd_seq, fp_os, fp_mac, label):
    e = profile[entity_id]
    rows.append({
        "entity_id": entity_id, "entity_type": e["entity_type"],
        "timestamp": ts, "source_ip": ip, "geo_city": geo[0], "geo_lat": geo[1], "geo_lon": geo[2],
        "resource_accessed": resource, "auth_method": auth,
        "session_duration_min": max(round(dur,2),0.1),
        "command_sequence": cmd_seq,
        "device_os": fp_os, "device_mac": fp_mac,
        "auth_success": True,
        "label": label
    })

for day in range(DAYS):
    date = START + timedelta(days=day)
    for e in entities:
        n_sessions = np.random.poisson(3) if e["entity_type"]=="user" else np.random.poisson(15)
        for _ in range(n_sessions):
            hr = np.random.normal((e["work_hours"][0]+e["work_hours"][1])/2, 2) % 24
            ts = date + timedelta(hours=hr, minutes=random.randint(0,59))
            resource = random.choice(e["resources"])
            dur = np.random.normal(e["avg_session_min"], e["avg_session_min"]*0.3)
            cmd_seq = ",".join(random.sample(["read","list","write","exec","connect"], k=random.randint(1,3)))
            add_row(e["entity_id"], ts, rand_ip(), e["home_geo"], resource, e["auth"], dur,
                    cmd_seq, e["os"], e["mac"], "normal")

df = pd.DataFrame(rows)

# ---------------------------------------------------------------
# 3. Inject labeled attack patterns (~2% of total volume)
# ---------------------------------------------------------------
attack_rows = []

# a) Brute force: rapid failed auths from one IP against one entity
for _ in range(25):
    victim = random.choice([e for e in entities if e["entity_type"]=="user"])
    ip = rand_ip()
    base_ts = START + timedelta(days=random.randint(0,DAYS-1), hours=random.randint(0,23))
    for k in range(random.randint(8,20)):
        ts = base_ts + timedelta(seconds=k*random.randint(2,15))
        r = {"entity_id": victim["entity_id"], "entity_type": victim["entity_type"], "timestamp": ts,
             "source_ip": ip, "geo_city": "unknown", "geo_lat": 0, "geo_lon": 0,
             "resource_accessed": random.choice(victim["resources"]), "auth_method": victim["auth"],
             "session_duration_min": 0.1, "command_sequence": "auth_attempt",
             "device_os": victim["os"], "device_mac": rand_mac(),
             "auth_success": False, "label": "brute_force"}
        attack_rows.append(r)

# b) Impossible travel: same entity, two distant geos, implausible time gap
for _ in range(20):
    victim = random.choice([e for e in entities if e["entity_type"]=="user"])
    ts1 = START + timedelta(days=random.randint(0,DAYS-1), hours=random.randint(0,23))
    ts2 = ts1 + timedelta(minutes=random.randint(5,30))  # too fast for real travel
    g1, g2 = random.sample(GEO_POOL, 2)
    for ts,g in [(ts1,g1),(ts2,g2)]:
        r = {"entity_id": victim["entity_id"], "entity_type": victim["entity_type"], "timestamp": ts,
             "source_ip": rand_ip(), "geo_city": g[0], "geo_lat": g[1], "geo_lon": g[2],
             "resource_accessed": random.choice(victim["resources"]), "auth_method": victim["auth"],
             "session_duration_min": np.random.uniform(1,10), "command_sequence": "read,connect",
             "device_os": victim["os"], "device_mac": victim["mac"],
             "auth_success": True, "label": "impossible_travel"}
        attack_rows.append(r)

# c) Credential stuffing: many entities, few IPs, high failure rate
for _ in range(6):
    ip = rand_ip()
    base_ts = START + timedelta(days=random.randint(0,DAYS-1), hours=random.randint(0,23))
    victims = random.sample([e for e in entities if e["entity_type"]=="user"], k=random.randint(15,30))
    for k, victim in enumerate(victims):
        ts = base_ts + timedelta(seconds=k*random.randint(1,5))
        r = {"entity_id": victim["entity_id"], "entity_type": victim["entity_type"], "timestamp": ts,
             "source_ip": ip, "geo_city": "unknown", "geo_lat": 0, "geo_lon": 0,
             "resource_accessed": random.choice(victim["resources"]), "auth_method": "password",
             "session_duration_min": 0.1, "command_sequence": "auth_attempt",
             "device_os": victim["os"], "device_mac": rand_mac(),
             "auth_success": random.random() < 0.1, "label": "credential_stuffing"}
        attack_rows.append(r)

# d) Lateral movement: compromised entity touches many NEW resources rapidly
for _ in range(15):
    victim = random.choice([e for e in entities if e["entity_type"] in ("user","service_account")])
    new_resources = [r for r in RESOURCE_POOL if r not in victim["resources"]]
    base_ts = START + timedelta(days=random.randint(0,DAYS-1), hours=random.randint(0,23))
    touched = random.sample(new_resources, k=min(random.randint(6,12), len(new_resources)))
    for k, res in enumerate(touched):
        ts = base_ts + timedelta(minutes=k*random.randint(1,4))
        r = {"entity_id": victim["entity_id"], "entity_type": victim["entity_type"], "timestamp": ts,
             "source_ip": rand_ip(), "geo_city": victim["home_geo"][0],
             "geo_lat": victim["home_geo"][1], "geo_lon": victim["home_geo"][2],
             "resource_accessed": res, "auth_method": victim["auth"],
             "session_duration_min": np.random.uniform(1,5), "command_sequence": "list,read,exec",
             "device_os": victim["os"], "device_mac": victim["mac"],
             "auth_success": True, "label": "lateral_movement"}
        attack_rows.append(r)

# e) Device spoofing: device_id reappears with mismatched fingerprint
for _ in range(12):
    victim = random.choice([e for e in entities if e["entity_type"]=="edge_device"])
    ts = START + timedelta(days=random.randint(0,DAYS-1), hours=random.randint(0,23))
    r = {"entity_id": victim["entity_id"], "entity_type": victim["entity_type"], "timestamp": ts,
         "source_ip": rand_ip(), "geo_city": victim["home_geo"][0],
         "geo_lat": victim["home_geo"][1], "geo_lon": victim["home_geo"][2],
         "resource_accessed": random.choice(victim["resources"]), "auth_method": victim["auth"],
         "session_duration_min": np.random.uniform(0.5,3), "command_sequence": "connect,write",
         "device_os": random.choice([o for o in OS_POOL if o != victim["os"]]),
         "device_mac": rand_mac(),  # different MAC than history
         "auth_success": True, "label": "device_spoofing"}
    attack_rows.append(r)

# f) Low-and-slow exfiltration: small off-hours access building up over days
for _ in range(8):
    victim = random.choice([e for e in entities if e["entity_type"]=="user"])
    start_day = random.randint(0, DAYS-15)
    for d in range(14):
        ts = START + timedelta(days=start_day+d, hours=random.choice([1,2,3,4]), minutes=random.randint(0,59))
        r = {"entity_id": victim["entity_id"], "entity_type": victim["entity_type"], "timestamp": ts,
             "source_ip": rand_ip(), "geo_city": victim["home_geo"][0],
             "geo_lat": victim["home_geo"][1], "geo_lon": victim["home_geo"][2],
             "resource_accessed": random.choice(RESOURCE_POOL), "auth_method": victim["auth"],
             "session_duration_min": np.random.uniform(0.5,2), "command_sequence": "read",
             "device_os": victim["os"], "device_mac": victim["mac"],
             "auth_success": True, "label": "low_slow_exfil"}
        attack_rows.append(r)

# g) Insider drift (edge case, ambiguous): legit user slowly expands footprint
for _ in range(6):
    victim = random.choice([e for e in entities if e["entity_type"]=="user"])
    new_resources = [r for r in RESOURCE_POOL if r not in victim["resources"]]
    for d in range(20):
        ts = START + timedelta(days=random.randint(0,DAYS-1), hours=random.randint(*victim["work_hours"]))
        res = random.choice(new_resources[:3]) if random.random()<0.5 else random.choice(victim["resources"])
        r = {"entity_id": victim["entity_id"], "entity_type": victim["entity_type"], "timestamp": ts,
             "source_ip": rand_ip(), "geo_city": victim["home_geo"][0],
             "geo_lat": victim["home_geo"][1], "geo_lon": victim["home_geo"][2],
             "resource_accessed": res, "auth_method": victim["auth"],
             "session_duration_min": np.random.uniform(2,10), "command_sequence": "read,write",
             "device_os": victim["os"], "device_mac": victim["mac"],
             "auth_success": True, "label": "insider_drift"}
        attack_rows.append(r)

attack_df = pd.DataFrame(attack_rows)
full = pd.concat([df, attack_df], ignore_index=True).sort_values("timestamp").reset_index(drop=True)

print(f"Total events: {len(full)}")
print(full["label"].value_counts())
print(f"Attack fraction: {(full['label']!='normal').mean()*100:.2f}%")

full.to_csv("/home/claude/anomaly_project/access_logs.csv", index=False)
print("Saved access_logs.csv")
