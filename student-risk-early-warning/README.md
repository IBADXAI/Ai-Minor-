# Early-Warning System for Student Academic Risk

**Course:** Programming for Artificial Intelligence (PFAI) – Final Minor Assignment, Fall 2026
**University:** City University of Science & Information Technology (CUSIT), Peshawar
**Student:** Ibad ur Rahman (ID 16518)

## Goal
Predict whether a student is likely to **Pass** or **Fail** a course from academic and
engagement data, so the university can offer support early. Two scikit-learn models
(Decision Tree and Logistic Regression) are trained, compared and interpreted.

## Project structure
| File | Purpose |
|------|---------|
| `generate_data.py` | Creates the synthetic dataset (seeded, reproducible) |
| `data/student_performance.csv` | 500 synthetic student records, no personal information |
| `early_warning_student_risk.ipynb` | Main notebook: preparation, models, evaluation, recommendations |
| `requirements.txt` | Python packages needed |

## Dataset
Synthetic data (see `generate_data.py`): a hidden ability value drives attendance, quiz
marks, assignment marks, weekly study hours and previous GPA; the pass/fail label comes
from a noisy probability model so that outcomes are realistic and not perfectly
predictable. About 5% of values in four columns are blanked to practise missing-data handling.

## How to run
```bash
pip install -r requirements.txt
python generate_data.py                  # optional: regenerates the same CSV
jupyter notebook early_warning_student_risk.ipynb   # Kernel > Restart & Run All
```
