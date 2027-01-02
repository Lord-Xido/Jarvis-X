#!/usr/bin/env python3
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest()=="9bd5af7f2c09f259ae2c6eee14bef32a9307113aeb8c5326b9f572203dfc6182"
x=json.loads(p.read_bytes());t=x['tasks'];ids={r['instance_id'] for r in t}
assert len(t)==len(ids)==50
assert len({r['repo'] for r in t})==12
assert not ids.intersection(x['excluded_prior_pilot'])
assert all(set(r)=={'instance_id','repo','base_commit','difficulty'} for r in t)
assert sum(x['repo_counts'].values())==50
print("PASS: exact 50 metadata-only tasks / 12 repos / 8 exclusions")
