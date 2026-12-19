"""CSC4104 team project: numerical methods toolkit (one module per team member)."""
from .common import ValidationError, load_series
from .a_error import error_report
from .b_interp import interpolate
from .c_fit import fit_line
from .d_roots import bisection, newton
from .e_diff import forward_diff, backward_diff, central_diff, second_derivative, h_study, rate_of_change
from .f_integ import trapz, simpson
from .g_ode import solve_euler, solve_rk4, compare_with_exact
