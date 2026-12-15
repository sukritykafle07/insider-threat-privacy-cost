"""Step 1: build one feature row per user from the raw CERT r4.2 logs.

Reads   <data-dir>/r4.2/{email,logon,device,file,psychometric}.csv
        <data-dir>/answers/insiders.csv                 (labels: the 70 r4.2 insiders)
Writes  <data-dir>/processed/user_features_combined.csv  (30 behavioural + 10 VADER features)

Usage:  python scripts/01_build_features.py --data-dir data
Runtime: about 15-25 minutes (VADER scores all 2.6 million emails). Needs ~8 GB RAM.
"""
import argparse
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import data, features  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--fix-attachment-bug", action="store_true",
                    help="count real attachments (changes the features, so results will differ "
                         "from the thesis)")
    args = ap.parse_args()

    raw = os.path.join(args.data_dir, "r4.2")
    out_dir = data.processed_dir(args.data_dir)
    os.makedirs(out_dir, exist_ok=True)

    insiders = set(data.load_answer_key(args.data_dir)["user"])
    print("Building behavioural features ...")
    beh = features.behavioural_features(raw, insiders, fix_attachment_bug=args.fix_attachment_bug)
    print(f"  {len(beh)} users, {int(beh['label'].sum())} insiders")
    print("Scoring every email with VADER (this is the slow part) ...")
    nlp = features.vader_features(raw)
    combined = features.combine(beh, nlp)
    path = os.path.join(out_dir, data.FEATURES_FILE)
    combined.to_csv(path, index=False)
    print(f"Saved {path}: {combined.shape[0]} users x {combined.shape[1]} columns")


if __name__ == "__main__":
    main()
