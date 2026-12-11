# Healthcare Triage Prediction

Emergency departments have to decide quickly who needs care first. This classifier predicts a patient's triage level from their vital signs and symptoms and shows how that could shape staffing during busy hours.

**Live case study:** https://jayd409.github.io/projects/healthcare-triage-prediction/

## Business question
Can an emergency department predict a patient's triage level (ESI 1-5) from vital signs and presentation?

## Approach
- Generates patients using published Emergency Severity Index level proportions.
- Engineers features such as shock index and pulse pressure from vital signs.
- Trains a decision tree and a one-vs-rest logistic regression (both from scratch) on 80% of patients and evaluates on the held-out 20%.

## Key results
- Decision tree test accuracy 77.10% versus 41.90% for always predicting the most common level.
- Level 1 (most critical) patients are identified perfectly (precision and recall 1.000).
- Level 4 is the hardest level to separate (recall 0.495).
- The logistic regression reaches 69.30% test accuracy.

## Data
Simulated with a fixed random seed, so every run produces identical results.

## How to run
Requires Python 3.9 or newer.

```bash
git clone https://github.com/jayd409/healthcare-triage-prediction.git
cd healthcare-triage-prediction
pip install -r requirements.txt
python main.py
```

Then open `outputs/triage_dashboard.html` in a browser.

## Outputs
- `outputs/triage_dashboard.html`

## Project structure
```
.gitignore
main.py
requirements.txt
src/data.py
src/evaluation.py
src/features.py
src/model.py
src/utils.py
```

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn

## Author
Jay Desai · [desai.p.jay@gmail.com](mailto:desai.p.jay@gmail.com) · [Portfolio](https://jayd409.github.io) · [GitHub](https://github.com/jayd409)
