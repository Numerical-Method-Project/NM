# CSC4104 Numerical Methods - Team Project
**Server power monitoring: from raw data to a decision**  (Badr University in Assiut, Faculty of Artificial Intelligence)

Team: Reem Yaser, Mariam Yaser, Sara Mohamed, Salma Mohmoud, Shaymaa Shaaban, Menna Karam

## Question we answer
A server ramps up its load. Using one shared series of 49 power readings (one per minute):
can we trust the readings (A), what is the missing value (B), what is the trend (C),
**when does the power reach the 350 W service limit** (D), how fast is it changing then (E),
how much energy was used (F), and what will the power be later (G)?

## How to run
```bash
pip install -r requirements.txt
python data/gen_data.py      # (optional) regenerate data/data_raw.csv and data/data.csv
python main.py               # runs A -> G, prints results, writes figures/ and results/results.json
python -m pytest -q          # 40 tests
```

## Layout
| Path | Content | Owner |
|---|---|---|
| `data/gen_data.py`, `data/*.csv`, `data/DATA_CARD.md` | data generation, raw + cleaned data, data card | Sara Mohamed (A) |
| `nm/a_error.py` `error_report` | absolute / relative / % error, accept or reject | Sara Mohamed (A) |
| `nm/b_interp.py` `interpolate` | linear interpolation, extrapolation flag | Sara Mohamed (B) |
| `nm/c_fit.py` `fit_line` | least squares line, residuals, SSE | Mariam Yaser (C) |
| `nm/d_roots.py` `bisection`, `newton` | root finding, decision time | Mariam Yaser (D) |
| `nm/e_diff.py` forward/backward/central/second derivative, `h_study` | finite differences | Reem Yaser (E) |
| `nm/f_integ.py` `trapz`, `simpson` | energy | Salma Mohmoud (F) |
| `nm/g_ode.py` `solve_euler`, `solve_rk4` | ODE forecast | Shaymaa Shaaban (G) |
| `main.py`, `tests/test_h_team_cases.py`, this README | integration, team tests | Menna Karam (H) |

## Rules followed
- Every method is hand-coded with plain Python (no `scipy.integrate`, `scipy.optimize`, `odeint`).
  NumPy is not used by the methods; the only NumPy-style helper allowed is least squares, and we coded it in closed form.
- Every function validates its inputs and raises `ValidationError` (sign change, h <= 0, constant x, duplicate x, odd Simpson intervals...).
- Every numeric result comes with an error estimate, iteration count or stated limit.

## Data
Simulated (not measured). See `data/DATA_CARD.md`.

## AI disclosure
An AI assistant (Claude) was used to draft the code, tests, data script, report and slides.
Each member must be able to explain her own part line by line (see `docs/STUDY_GUIDE_AR.md`).
