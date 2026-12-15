# Data (not included)

This project uses the **CMU CERT Insider Threat Test Dataset, release r4.2** (synthetic data:
1,000 users, 70 insiders, about 17 months of logs). It is not redistributed here.

Download it from Carnegie Mellon University's KiltHub repository
(search for "CERT Insider Threat Test Dataset"; you need `r4.2.tar.bz2` and `answers.tar.bz2`)
and arrange it like this:

```
data/
  r4.2/            logon.csv, device.csv, file.csv, email.csv, http.csv, psychometric.csv, LDAP/
  answers/         insiders.csv and the r4.2-1, r4.2-2, r4.2-3 folders
  processed/       created by the scripts
```

Then run `scripts/01_build_features.py` and `scripts/02_extract_ldap.py`. Everything in `data/`
is ignored by git.

Please follow the dataset's terms of use and cite it:

> B. Lindauer, "Insider Threat Test Dataset," Carnegie Mellon University, Software Engineering
> Institute, 2020.
