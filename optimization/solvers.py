"""Solver name -> estimate_position(sensors, tdoa, c, **options) registry."""

from optimization.unconstrained_solver.linear_least_squares import estimate_position as estimate_linear
from optimization.unconstrained_solver.gradient_descent import estimate_position as estimate_gradient_descent
from optimization.unconstrained_solver.newton_method import estimate_position as estimate_newton
from optimization.unconstrained_solver.gauss_newton import estimate_position as estimate_gauss_newton
from optimization.unconstrained_solver.levenberg_marquardt import estimate_position as estimate_lm
from optimization.constrained_solver.sqp import estimate_position as estimate_sqp
from optimization.constrained_solver.active_set import estimate_position as estimate_active_set
from optimization.constrained_solver.barrier import estimate_position as estimate_barrier
from optimization.constrained_solver.penalty import estimate_position as estimate_penalty
from optimization.constrained_solver.augmented_lagrangian import estimate_position as estimate_augmented_lagrangian
from optimization.constrained_solver.interior_point import estimate_position as estimate_interior_point

SOLVERS = {'linear_least_squares': estimate_linear,
           'gradient_descent': estimate_gradient_descent,
           'newton_method': estimate_newton,
           'gauss_newton': estimate_gauss_newton,
           'levenberg_marquardt': estimate_lm,
           'sqp': estimate_sqp,
           'active_set': estimate_active_set,
           'barrier': estimate_barrier,
           'penalty': estimate_penalty,
           'augmented_lagrangian': estimate_augmented_lagrangian,
           'interior_point': estimate_interior_point}
