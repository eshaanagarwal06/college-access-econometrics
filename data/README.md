# Data access

This repository intentionally does not bundle student-level microdata. Obtain the original HSLS:09 public-use Postsecondary Education Transcript Study and Student Records data from NCES and locate `hsls_17_student_pets_sr_v1_0.dta` (the file named in the original paper). Place it under `data/raw/` or provide its absolute path. Check the dataset version, codebook and redistribution terms before using or sharing it. The pipeline only writes aggregate tables, which should still be reviewed for disclosure risk before publication.

The analysis requires the following original fields: STU_ID, W4STUDENT, X4PS1SELECT, X1TXMTSCOR, X3TGPATOT, X2SESQ5, X1SESQ5, X2SEX, X2RACE, X1PAREDU, X1STUEDEXPCT, X1PAREDEXPCT, X1CONTROL, X1LOCALE and X2DUALLANG. See the original paper's cleaning do-file (pp. 40–42).
