# Data card

| Field | Value |
|---|---|
| Name | Server power draw during a load ramp-up |
| Source | **Simulated** by `data/gen_data.py` (seed 42). Not measured on a real device. Generated on 2026-12-18. |
| Link | none (script is the source; regenerate with `python data/gen_data.py`) |
| Model | P(t) = 400 - 250 e^(-t/15)  [W, t in minutes] -> solves dP/dt = (400-P)/15 |
| Points | 49 (t = 0..48 min), step 1 min (uniform, 48 intervals, even) |
| Columns | `t_min` (minutes), `power_w` (watts) |
| Noise | Gaussian, 2 % relative |
| Missing reading | t = 17 min (blank on purpose; estimated by member B) |
| Reading with known error | t = 30 min is true value x 1.04 (+4 %); certified reference = 366.166 W |
| Manual edits | none. Raw file `data_raw.csv` is the original; `data.csv` differs only in number formatting |
| Service limit | 350 W (decision threshold) |
| Rated maximum | 400 W (used as P_MAX in the model) |

Limitations: simulated data follow an exact exponential law, so the model fits better than real data would.
