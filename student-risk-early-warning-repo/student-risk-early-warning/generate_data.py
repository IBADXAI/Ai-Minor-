"""Generate the synthetic student-performance dataset used in the assignment.

The data is SYNTHETIC (no real students). Each record is simulated as follows:
  1. A hidden "ability" value is drawn for every student (normal distribution).
  2. Academic / engagement features are generated from ability plus random noise,
     so they are realistically correlated with each other but not identical.
  3. The pass/fail label is drawn from a logistic (probability) model of the
     features, so the outcome is noisy: some weak students pass and some strong
     students fail, as in real life.
  4. About 4-6% of values in a few columns are blanked out to create missing data
     that must be handled in the notebook.

No names, IDs or other personally identifying information are produced.
Run:  python generate_data.py
"""
import numpy as np
import pandas as pd

SEED = 42
N_STUDENTS = 500
OUT_PATH = "data/student_performance.csv"

rng = np.random.default_rng(SEED)

# Step 1: hidden ability (not saved in the CSV)
ability = rng.normal(0, 1, N_STUDENTS)

# Step 2: features derived from ability + noise, clipped to realistic ranges
attendance = np.clip(78 + 9 * ability + rng.normal(0, 8, N_STUDENTS), 30, 100)
quiz_avg = np.clip(60 + 11 * ability + rng.normal(0, 9, N_STUDENTS), 5, 100)
assignment_avg = np.clip(66 + 10 * ability + rng.normal(0, 9, N_STUDENTS), 10, 100)
study_hours = np.clip(9 + 3.0 * ability + rng.normal(0, 3, N_STUDENTS), 0, 30)
previous_gpa = np.clip(2.8 + 0.5 * ability + rng.normal(0, 0.35, N_STUDENTS), 1.0, 4.0)

# Step 3: pass/fail from a noisy logistic model (Pass = 1 internally)
score = (
    0.045 * (attendance - 75)
    + 0.050 * (quiz_avg - 58)
    + 0.030 * (assignment_avg - 65)
    + 0.080 * (study_hours - 9)
    + 0.900 * (previous_gpa - 2.8)
    + 1.2                      # intercept -> roughly 70-75% of students pass
)
p_pass = 1 / (1 + np.exp(-score))
passed = rng.random(N_STUDENTS) < p_pass

df = pd.DataFrame(
    {
        "attendance_pct": attendance.round(1),
        "quiz_avg": quiz_avg.round(1),
        "assignment_avg": assignment_avg.round(1),
        "study_hours_per_week": study_hours.round(1),
        "previous_gpa": previous_gpa.round(2),
        "final_result": np.where(passed, "Pass", "Fail"),
    }
)

# Step 4: inject missing values (the label is never blanked)
for col, frac in [("attendance_pct", 0.05), ("quiz_avg", 0.04),
                  ("study_hours_per_week", 0.06), ("previous_gpa", 0.05)]:
    idx = rng.choice(N_STUDENTS, size=int(frac * N_STUDENTS), replace=False)
    df.loc[idx, col] = np.nan

df.to_csv(OUT_PATH, index=False)
print(f"Saved {len(df)} rows to {OUT_PATH}")
print(df["final_result"].value_counts())
