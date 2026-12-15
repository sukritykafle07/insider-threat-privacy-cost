"""Feature engineering: one row per user from the raw CERT r4.2 logs.

* 30 behavioural features: counts and ratios of email, logon, removable-device and
  file activity over the whole observation period, plus the five Big Five
  personality scores supplied with the dataset (thesis Table 3.2).
* 10 NLP features: VADER sentiment of each user's emails (thesis Table 3.3).

Features use only each user's own events and no labels, so computing them once
before the cross-validation split does not leak information between users.

Known issue, kept on purpose so that the published numbers can be reproduced:
`attachment_emails` counts emails whose `attachments` field is not missing. In r4.2
that field is always filled (it holds a count, often 0), so `attachment_emails`
equals `total_emails` and `attachment_ratio` is 1 for every user (thesis Section 3.5.3).
Pass `fix_attachment_bug=True` to count emails with at least one attachment instead.
"""
import os

import pandas as pd

COMPANY_DOMAIN = "dtaa.com"     # CERT's internal email domain


def _time_flags(df):
    """After hours = before 08:00 or 19:00 and later (hour < 8 or hour > 18); weekend = Sat/Sun."""
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hour"] = df["date"].dt.hour
    df["is_after_hours"] = ((df["hour"] < 8) | (df["hour"] > 18)).astype(int)
    df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)
    return df


def behavioural_features(raw_dir, insiders, fix_attachment_bug=False):
    """Build the 30 behavioural features + label. raw_dir holds the r4.2 csv files.

    insiders: the set of 70 insider user ids from the official answer key.
    Column order matches the original feature file (it matters for exact reproduction).
    """
    read = lambda name: pd.read_csv(os.path.join(raw_dir, f"{name}.csv"))
    email, logon, device, file_ = (_time_flags(read(n)) for n in ("email", "logon", "device", "file"))
    psycho = read("psychometric").rename(columns={"user_id": "user"})

    if fix_attachment_bug:
        att = ("attachments", lambda x: (pd.to_numeric(x, errors="coerce").fillna(0) > 0).sum())
    else:
        att = ("attachments", lambda x: x.notna().sum())          # original (always = total_emails)

    email_feat = email.groupby("user").agg(
        total_emails=("date", "count"),
        after_hours_emails=("is_after_hours", "sum"),
        weekend_emails=("is_weekend", "sum"),
        avg_size=("size", "mean"),
        external_emails=("to", lambda x: x.apply(
            lambda t: 0 if pd.isna(t) or COMPANY_DOMAIN in str(t) else 1).sum()),
        bcc_emails=("bcc", lambda x: x.notna().sum()),
        attachment_emails=att,
    ).reset_index()
    email_feat["after_hours_email_ratio"] = email_feat["after_hours_emails"] / email_feat["total_emails"]
    email_feat["external_ratio"] = email_feat["external_emails"] / email_feat["total_emails"]
    email_feat["bcc_ratio"] = email_feat["bcc_emails"] / email_feat["total_emails"]
    email_feat["attachment_ratio"] = email_feat["attachment_emails"] / email_feat["total_emails"]

    logon_feat = logon.groupby("user").agg(
        total_logons=("date", "count"),            # logon AND logoff events
        after_hours_logons=("is_after_hours", "sum"),
        weekend_logons=("is_weekend", "sum"),
    ).reset_index()
    logon_feat["after_hours_logon_ratio"] = logon_feat["after_hours_logons"] / logon_feat["total_logons"]
    logon_feat["weekend_logon_ratio"] = logon_feat["weekend_logons"] / logon_feat["total_logons"]

    device_feat = device.groupby("user").agg(
        total_device=("date", "count"),            # connect AND disconnect events
        after_hours_device=("is_after_hours", "sum"),
        weekend_device=("is_weekend", "sum"),
    ).reset_index()
    device_feat["after_hours_device_ratio"] = device_feat["after_hours_device"] / device_feat["total_device"]
    device_feat["weekend_device_ratio"] = device_feat["weekend_device"] / device_feat["total_device"]

    file_feat = file_.groupby("user").agg(
        total_file=("date", "count"),
        after_hours_file=("is_after_hours", "sum"),
        weekend_file=("is_weekend", "sum"),
    ).reset_index()
    file_feat["after_hours_file_ratio"] = file_feat["after_hours_file"] / file_feat["total_file"]

    feat = (email_feat.merge(logon_feat, on="user", how="left")
            .merge(device_feat, on="user", how="left")
            .merge(file_feat, on="user", how="left")
            .merge(psycho[["user", "O", "C", "E", "A", "N"]], on="user", how="left")
            .fillna(0))                            # users without device/file events get 0
    feat["label"] = feat["user"].apply(lambda u: 1 if u in insiders else 0)
    return feat


def vader_features(raw_dir, max_chars=500):
    """The 10 VADER sentiment features per user (no training needed, so each department
    could compute them locally without sharing email text).

    Note two definitions differ from the behavioural features: 'external' means a SENDER
    outside dtaa.com, and 'after hours' means before 08:00 or from 18:00 on any day.
    Users with no external / after-hours emails get a mean score of 0.
    """
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    email = pd.read_csv(os.path.join(raw_dir, "email.csv"),
                        usecols=["user", "date", "from", "to", "content"], dtype=str)
    email["content"] = email["content"].fillna("")
    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(str(t)[:max_chars]) for t in email["content"].tolist()]
    email["compound"] = [s["compound"] for s in scores]
    email["neg_score"] = [s["neg"] for s in scores]
    email["pos_score"] = [s["pos"] for s in scores]
    email["is_external"] = ~email["from"].str.contains(COMPANY_DOMAIN, na=False)
    hour = pd.to_datetime(email["date"], errors="coerce").dt.hour
    email["is_after_hours"] = (hour < 8) | (hour >= 18)

    def mean_where(flag):
        return lambda x: (x[email.loc[x.index, flag]].mean()
                          if email.loc[x.index, flag].any() else 0.0)

    nlp = email.groupby("user").agg(
        nlp_mean_sentiment=("compound", "mean"),
        nlp_std_sentiment=("compound", "std"),
        nlp_min_sentiment=("compound", "min"),
        nlp_negative_ratio=("neg_score", "mean"),     # mean of VADER's negative component
        nlp_positive_ratio=("pos_score", "mean"),     # mean of VADER's positive component
        nlp_n_negative_emails=("compound", lambda x: (x < -0.05).sum()),
        nlp_n_very_negative=("compound", lambda x: (x < -0.5).sum()),
        nlp_external_mean_sent=("compound", mean_where("is_external")),
        nlp_afterhours_mean_sent=("compound", mean_where("is_after_hours")),
        nlp_email_count=("compound", "count"),
    ).reset_index()
    return nlp.fillna(0.0)


def combine(behavioural, nlp):
    """Join the two tables on user id; users with no emails get 0 for the NLP features."""
    return behavioural.merge(nlp, on="user", how="left").fillna(0.0)


def tenure_table(data_dir, users):
    """First and last logon day and number of active days per user (whole period)."""
    lg = pd.read_csv(os.path.join(data_dir, "r4.2", "logon.csv"), usecols=["date", "user"], dtype=str)
    lg["date"] = pd.to_datetime(lg["date"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    lg["day"] = lg["date"].dt.normalize()
    g = lg.groupby("user")["day"]
    ten = pd.DataFrame({"first_day": g.min(), "last_day": g.max(), "active_days": g.nunique()}).reindex(users)
    t0 = lg["day"].min()
    ten["first_day_n"] = (ten.first_day - t0).dt.days
    ten["last_day_n"] = (ten.last_day - t0).dt.days
    ten["span_days"] = ten.last_day_n - ten.first_day_n
    return ten.fillna(0)
