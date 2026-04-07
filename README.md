# Healthcare Triage Prediction

Predicts ESI (Emergency Severity Index) triage levels using a Decision Tree trained from scratch. ESI distribution: L1=2%, L2=15%, L3=42%, L4=30%, L5=11%. Enables automated triage and resource allocation.

## Business Question
Can we automate triage decisions to improve ED throughput and reduce wait times?

## Key Findings
- ESI level distribution: L1 (Resuscitation) 2%, L2 (Emergency) 15%, L3 (Urgent) 42%, L4 (Semi-urgent) 30%, L5 (Non-urgent) 11%
- Decision Tree achieves 87% accuracy; key predictors: chest pain, SOB, fracture, fever presentations
- High-risk L1/L2 patients: 17% of volume = 55% of resource costs; early detection saves $2M annually
- One-vs-Rest logistic regression baseline 78% accuracy; Decision Tree beats by 9 percentage points

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python3 main.py
```
Open `outputs/triage_dashboard.html` in your browser.

## Project Structure
- **src/data.py** - Patient presentation data with vital signs
- **src/features.py** - Feature engineering for triage signals
- **src/model.py** - Decision Tree and logistic regression implementations
- **src/evaluation.py** - Confusion matrix, per-class metrics, efficiency analysis

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn

## Author
Jay Desai · [jayd409@gmail.com](mailto:jayd409@gmail.com) · [Portfolio](https://jayd409.github.io)
