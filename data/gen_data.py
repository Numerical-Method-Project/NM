"""Member A: generate the team dataset (reproducible, seed fixed).

Scenario: electrical power draw of a server during a load ramp-up.
    P(t) = P_MAX - (P_MAX - P0) * exp(-t / TAU)       [watts, t in minutes]
This is the solution of the ODE  dP/dt = (P_MAX - P) / TAU.

The data are SIMULATED (not measured on a real device). The script itself is part of
the delivery so that anyone can regenerate exactly the same files.

Outputs:
    data_raw.csv   original readings, saved BEFORE any cleaning
    data.csv       cleaned file used by the whole team
"""
import csv
import math
import os
import random

P0, P_MAX, TAU = 150.0, 400.0, 15.0     # W, W, min
N_POINTS = 49                           # t = 0..48 min, step 1 min (48 intervals: even)
NOISE = 0.02                            # 2 % relative Gaussian noise
SEED = 42
MISSING_T = 17                          # one reading lost
CALIBRATED_T = 30                       # reading with a known 4 % error
HERE = os.path.dirname(os.path.abspath(__file__))


def true_power(t):
    return P_MAX - (P_MAX - P0) * math.exp(-t / TAU)


def main():
    rng = random.Random(SEED)
    rows = []
    for t in range(N_POINTS):
        p = true_power(t) * (1.0 + rng.gauss(0.0, NOISE))
        if t == CALIBRATED_T:
            p = true_power(t) * 1.04          # known error: +4 %
        rows.append([t, round(p, 3)])
    rows[MISSING_T][1] = ""                   # lost reading

    with open(os.path.join(HERE, "data_raw.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_min", "power_w"])
        w.writerows(rows)

    # Cleaning step: numbers are kept as they are (no manual edits to any value);
    # we only validate the format. The lost reading stays blank on purpose:
    # member B estimates it by interpolation.
    cleaned = []
    for t, p in rows:
        cleaned.append([t, p if p == "" else f"{float(p):.3f}"])
    with open(os.path.join(HERE, "data.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_min", "power_w"])
        w.writerows(cleaned)
    print(f"wrote {len(rows)} rows; true P({CALIBRATED_T}) = {true_power(CALIBRATED_T):.3f} W")


if __name__ == "__main__":
    main()
