"""Step 2: build the table of organisational units (LDAP) used for department clients.

The r4.2 LDAP folder holds one csv per month. Each user is assigned the unit recorded
at their FIRST appearance. The result is cached as <data-dir>/processed/ldap_roles_r42.csv.

If <data-dir>/r4.2/LDAP/ already exists it is used directly. Otherwise pass the
original archive with --archive. The 4.8 GB r4.2.tar.bz2 is made of several
concatenated bzip2 streams, which Python's tarfile cannot read completely, so the
LDAP files are extracted with GNU tar (+ lbzip2 if installed). This can take 10-40 min.

Usage:  python scripts/02_extract_ldap.py --data-dir data [--archive path/to/r4.2.tar.bz2]
"""
import argparse
import glob
import os
import pathlib
import shutil
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import data  # noqa: E402

KEEP = ["user", "role", "business_unit", "functional_unit", "department", "team"]


def build_table(files):
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["month"] = os.path.basename(f)[:-4]
        frames.append(d)
    t = pd.concat(frames, ignore_index=True)
    if "user_id" in t.columns:
        t = t.rename(columns={"user_id": "user"})
    t = t.sort_values("month").drop_duplicates("user", keep="first")   # unit at first appearance
    return t[[c for c in KEEP if c in t.columns]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--archive", help="path to r4.2.tar.bz2 (only needed if r4.2/LDAP is missing)")
    args = ap.parse_args()

    ldap_dir = os.path.join(args.data_dir, "r4.2", "LDAP")
    files = sorted(glob.glob(os.path.join(ldap_dir, "*.csv")))
    if not files:
        if not args.archive:
            sys.exit(f"No LDAP csv files in {ldap_dir}. Pass --archive path/to/r4.2.tar.bz2")
        out = os.path.join(args.data_dir, "_ldap_extract")
        os.makedirs(out, exist_ok=True)
        prog = "lbzip2" if shutil.which("lbzip2") else "bzip2"
        print(f"Extracting LDAP files with GNU tar + {prog} (one full pass over the archive) ...")
        t0 = time.time()
        subprocess.run(["tar", f"--use-compress-program={prog}", "-xf", args.archive, "-C", out,
                        "--wildcards", "*LDAP/*.csv"], check=True)
        print(f"  done in {(time.time() - t0) / 60:.1f} min")
        files = sorted(glob.glob(os.path.join(out, "**", "LDAP", "*.csv"), recursive=True))

    table = build_table(files)
    assert len(table) <= 1100, "More than 1,100 users: this LDAP folder is not from r4.2"
    os.makedirs(data.processed_dir(args.data_dir), exist_ok=True)
    path = os.path.join(data.processed_dir(args.data_dir), data.LDAP_FILE)
    table.to_csv(path, index=False)
    print(f"Saved {path}: {len(table)} users")
    print("Units per column:", {c: table[c].nunique() for c in KEEP[1:] if c in table.columns})


if __name__ == "__main__":
    main()
