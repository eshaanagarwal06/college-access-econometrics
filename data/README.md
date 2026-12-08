# Data access

Use the NCES HSLS:09 public-use PETS/PEAR v1.0 Stata student file from the [NCES data page](https://nces.ed.gov/surveys/hsls09/hsls09_data.asp) or [Online Codebook](https://nces.ed.gov/datalab/onlinecodebook/). Place the original file at `data/raw/hsls09_16_student_pets_pear_v1_0.dta` (or pass its existing path to `--input`). The school file is not needed.

The verified input SHA-256 is `4d37aa9e921592462e3aee344aced0ee5a1bb8652400201ca731e3c448880dd7`. Expected input: 23,503 records, 15,909 in the analytic domain. The script records the actual hash, versions and sample flow for each run. A different hash is not an interchangeable data version; investigate before comparing results.

Keep all microdata, IDs, extracts and source archives local. No student-level data are written by the analysis. Review aggregates and applicable NCES disclosure rules before publication. See `docs/data_dictionary.md` for fields, classification and survey documentation.
