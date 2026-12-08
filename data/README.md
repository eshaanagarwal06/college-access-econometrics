# Data access

Obtain the NCES HSLS:09 public-use 2009–16 PETS/PEAR v1.0 Stata **student** file from the [NCES data page](https://nces.ed.gov/surveys/hsls09/hsls09_data.asp) or [Online Codebook](https://nces.ed.gov/datalab/onlinecodebook/). Place the unmodified file at `data/raw/hsls09_16_student_pets_pear_v1_0.dta` or supply its path using `--input`. The school file and later outcomes are not needed.

Expected SHA-256: `4d37aa9e921592462e3aee344aced0ee5a1bb8652400201ca731e3c448880dd7`.

The source contains 23,503 records; 15,909 enter the analysis. The runner records the actual input fingerprint and sample flow. Investigate a different hash before comparing results. The repository does not distribute microdata or student IDs. Keep data, extracts and diagnostic results local and follow the applicable NCES disclosure guidance. See the [data dictionary](../docs/data_dictionary.md) and [replication notes](../docs/replication.md).
