from dataclasses import dataclass, field
import casadi as ca
import numpy as onp
from scipy.linalg import block_diag
from scipy.sparse import block_diag, csc_matrix, diags
from numba import njit
from scipy.optimize import minimize_scalar
from scipy.interpolate import make_interp_spline
from argparse import Namespace
import pandas as pd
from scipy.spatial import KDTree
import jax.numpy as jnp
import time
import json


data = pd.read_csv("scale0.25_Oschersleben_waypoints.csv")
df = data[["X", "Y"]].copy()

x = onp.asarray(df["X"].to_numpy(), dtype=float)
y = onp.asarray(df["Y"].to_numpy(), dtype=float)

dx = onp.diff(x)
dy = onp.diff(y)
segment_lengths = onp.sqrt(dx**2 + dy**2)

track_length = float(segment_lengths.sum())
theta = onp.concatenate([onp.array([0.0]), onp.cumsum(segment_lengths)])

spline_x = make_interp_spline(theta, x, k=5, bc_type="periodic")
spline_y = make_interp_spline(theta, y, k=5, bc_type="periodic")

theta_min = float(theta.min())
theta_max = float(theta.max())

n_neighbors = 30

print("theta_max:", theta_max)


class ThetaLookupTable:
    def __init__(self, spline_x, spline_y, theta_min, theta_max, n_samples=50000):
        self.theta_samples = jnp.linspace(theta_min, theta_max, n_samples)
        theta_samples_np   = onp.asarray(self.theta_samples)
        self.x_samples     = spline_x(theta_samples_np)
        self.y_samples     = spline_y(theta_samples_np)

        self.positions = onp.column_stack([self.x_samples, self.y_samples])
        self.kdtree    = KDTree(self.positions)

    def query(self, x_query, y_query, k_neighbors=1):
        query_point = onp.array([[x_query, y_query]], dtype=float)
        if k_neighbors == 1:
            dist, idx = self.kdtree.query(query_point)
            return float(self.theta_samples[idx[0]])
        else:
            distances, indices = self.kdtree.query(query_point, k=k_neighbors)
            weights = 1.0 / (jnp.asarray(distances[0]) + 1e-10)
            weights /= weights.sum()
            theta_weighted = jnp.sum(self.theta_samples[indices[0]] * weights)
            return float(theta_weighted)

    def query_near_prev(
        self,
        x_query,
        y_query,
        theta_prev,
        k_neighbors=50,
        forward_only=True,
        max_forward_step=None,
        ):
        query_point = onp.array([[x_query, y_query]])
        distances, indices = self.kdtree.query(query_point, k=max(1, int(k_neighbors)))
        idx = onp.atleast_1d(indices[0]).astype(int)
        dists = onp.atleast_1d(distances[0]).astype(float)
        theta_candidates = self.theta_samples[idx].astype(float)

        L = self.track_length
        k = onp.round((theta_prev - theta_candidates) / L)
        theta_cont = theta_candidates + k * L

        if forward_only:
            theta_cont = onp.where(theta_cont < theta_prev, theta_cont + L, theta_cont)

        feasible = onp.arange(theta_cont.size)
        if forward_only and max_forward_step is not None:
            feasible = onp.where(theta_cont <= (theta_prev + float(max_forward_step)))[0]
            if feasible.size == 0:
                return float(theta_prev + float(max_forward_step))

        score = dists[feasible] + 1e-6 * onp.abs(theta_cont[feasible] - theta_prev)
        seed = float(theta_cont[feasible[onp.argmin(score)]])

        span = 2.0
        lo = seed - span
        hi = seed + span
        if forward_only:
            lo = max(lo, theta_prev)
            if max_forward_step is not None:
                hi = min(hi, theta_prev + float(max_forward_step))
        if hi <= lo:
            return float(seed)

        def dist2(th):
            xb = float(self.spline_x(th))
            yb = float(self.spline_y(th))
            dx = xb - x_query
            dy = yb - y_query
            return dx * dx + dy * dy

        res = minimize_scalar(dist2, bounds=(lo, hi), method='bounded')
        return float(res.x if res.success else seed)


find_theta = ThetaLookupTable(spline_x, spline_y, theta_min, theta_max, n_samples=10000000)


def lookup_xy(theta_query):
    return float(spline_x(theta_query)), float(spline_y(theta_query))


def lookup_phi(theta_query):
    dx = spline_x(theta_query, 1)
    dy = spline_y(theta_query, 1)
    return float(jnp.arctan2(dy, dx))


@dataclass
class MPCConfigDYN:
    NXK: int = 7
    NU: int = 2
    TK: int = 30
    Rk_ca: list = field(default_factory=lambda: onp.diag([0.0005, 2.0, 0.01]))
    Rdk_ca: list = field(default_factory=lambda: onp.diag([0.01, 2.0, 0.01]))

    q_contour: float = 30.0
    q_lag: float     = 3000.0
    q_theta: float   = 100.0

    num_param: int = 7

    N_IND_SEARCH: int = 20
    DTK: float    = 0.05
    dlk: float    = 3.0
    LENGTH: float = 4.298
    WIDTH: float  = 1.674
    LR: float = 1.50876
    LF: float = 0.88392
    WB: float = 0.88392 + 1.50876
    MAX_THETA: float = jnp.inf
    MIN_THETA: float = 0.0
    MAX_VI: float = 50.0
    MIN_VI: float = 0.0
    MIN_STEER: float = -0.4189
    MAX_STEER: float = 0.4189
    MAX_ACCEL: float = 50.5
    MAX_DECEL: float = -45.0
    MAX_STEER_V: float = 3.2
    MAX_SPEED: float = 50.0
    MIN_SPEED: float = 2.0
    MIN_POS_X: float = -jnp.inf
    MAX_POS_X: float = jnp.inf
    MIN_POS_Y: float = -jnp.inf
    MAX_POS_Y: float = jnp.inf
    MIN_SPEED_LAT: float = -jnp.inf
    MAX_SPEED_LAT: float = jnp.inf

    MASS: float = 1225.887
    I_Z: float  = 1560.3729
    TORQUE_SPLIT: float = 0.0

    CR0: float = 2.3451
    CR2: float = 0.0095


class STMPCCPlannerCasadi:
    def __init__(self, config, waypoints=None, param=None, init_state=None):
        self.waypoints = waypoints
        self.config = config
        self.look_theta = ThetaLookupTable(spline_x, spline_y, theta_min, theta_max, n_samples=1000000)
        self.theta_min = theta_min
        self.theta_max = theta_max
        self.track_length = float(theta_max - theta_min)
        self.theta_index = self.config.NXK - 1
        self.q_contour = self.config.q_contour
        self.q_lag     = self.config.q_lag
        self.q_theta   = self.config.q_theta
        self.DTK  = self.config.DTK
        self.MASS = self.config.MASS
        self.I_Z  = self.config.I_Z
        self.LF   = self.config.LF
        self.LR   = self.config.LR
        self.TORQUE_SPLIT = self.config.TORQUE_SPLIT
        self.CR0   = self.config.CR0
        self.CR2   = self.config.CR2
        self.theta_prev = float(self.theta_min)
        self.u_his = onp.array([0., 0.])

        if init_state is None:
            self.init_state = jnp.array([waypoints[1, 1], waypoints[1, 2], 6.0, 0.0, 0.0, 0.0, waypoints[1, 3]])
        else:
            self.init_state = jnp.asarray(init_state, dtype=float)

        self.theta0 = find_theta.query(self.init_state[0], self.init_state[1], k_neighbors=n_neighbors)
        self.param  = param

        self.mpc_prob_init()
        self.init_sol = None

    def plan(self, states, param, q):
        self.config.q_contour = q[0]
        self.config.q_lag     = q[1]
        self.config.q_theta   = q[2]
        self.param.BR = param[0]
        self.param.CR = param[1]
        self.param.DR = param[2]
        self.param.BF = param[3]
        self.param.CF = param[4]
        self.param.DF = param[5]
        self.param.CM = param[6]

        theta0 = self.look_theta.query(states[0], states[1], k_neighbors=n_neighbors)

        u, mpc_ref_path_x, mpc_ref_path_y, mpc_pred_x, mpc_pred_y = self.MPCC_Control(states, param, theta0)

        u[0] = u[0] / self.config.MASS

        return u

    def clip_input(self, u):
        u0 = ca.fmin(
            ca.fmax(u[0], self.config.MAX_DECEL * self.config.MASS),
            self.config.MAX_ACCEL * self.config.MASS)

        u1 = ca.fmin(
            ca.fmax(u[1], -self.config.MAX_STEER_V),
            self.config.MAX_STEER_V)

        return ca.vertcat(u0, u1)

    def clip_output(self, state):
        vx = ca.fmin(
             ca.fmax(state[2], self.config.MIN_SPEED),
             self.config.MAX_SPEED)

        steering = ca.fmin(
                    ca.fmax(state[6], self.config.MIN_STEER),
                    self.config.MAX_STEER)

        return ca.vertcat(
            state[0],
            state[1],
            vx,
            state[3],
            state[4],
            state[5],
            steering)

    def predictive_model(self, state, control_input, param):
        self.BR = param[0]
        self.CR = param[1]
        self.DR = param[2]
        self.BF = param[3]
        self.CF = param[4]
        self.DF = param[5]
        self.CM = param[6]

        state = self.clip_output(state)
        control_input = self.clip_input(control_input)

        X   = state[0]
        Y   = state[1]
        vx  = state[2]
        yaw = state[3]
        vy  = state[4]
        yaw_rate = state[5]
        steering_angle = state[6]

        Fxr = control_input[0]
        delta_v = control_input[1]

        vx_safe = ca.fmax(ca.fabs(vx), 0.05)
        vx_safe = ca.sign(vx) * vx_safe

        alfa_f = steering_angle - ca.atan2(yaw_rate * self.LF + vy, vx_safe)
        alfa_r = ca.atan2(yaw_rate * self.LR - vy, vx_safe)

        Ffy = self.DF * ca.sin(self.CF * ca.atan(self.BF * alfa_f))
        Fry = self.DR * ca.sin(self.CR * ca.atan(self.BR * alfa_r))

        Fx = self.CM * Fxr - self.CR0 - self.CR2 * vx_safe ** 2.0
        Frx = Fx * (1.0 - self.TORQUE_SPLIT)
        Ffx = Fx * self.TORQUE_SPLIT

        dx = vx_safe * ca.cos(yaw) - vy * ca.sin(yaw)
        dy = vx_safe * ca.sin(yaw) + vy * ca.cos(yaw)
        dvx = (1.0 / self.MASS) * (Frx - Ffy * ca.sin(steering_angle) + Ffx * ca.cos(steering_angle) + vy * yaw_rate * self.MASS)
        dyaw = yaw_rate
        dvy = (1.0 / self.MASS) * (Fry + Ffy * ca.cos(steering_angle) + Ffx * ca.sin(steering_angle) - vx_safe * yaw_rate * self.MASS)
        dyaw_rate = (1.0 / self.I_Z) * (Ffy * self.LF * ca.cos(steering_angle) - Fry * self.LR)
        dsteering = delta_v

        f = ca.vertcat(dx, dy, dvx, dyaw, dvy, dyaw_rate, dsteering)

        return f

    def euler(self, x, u, param):
        dt = self.DTK
        k1 = self.predictive_model(x, u, param)
        x_next = x + dt * k1
        return x_next

    def get_initial_guess(self, init_state, param, theta0):
        states     = onp.zeros((self.config.NXK, self.config.TK + 1), dtype=float)
        controls   = onp.zeros((self.config.NU, self.config.TK), dtype=float)
        theta_arr  = onp.zeros(self.config.TK + 1, dtype=float)
        vi_arr     = onp.zeros(self.config.TK, dtype=float)

        states[:, 0] = init_state
        theta_arr[0] = theta0

        for t in range(self.config.TK):
            u_t = jnp.array([0.0, 0.0], dtype=float)
            controls[:, t] = u_t
            x_next = self.euler(states[:, t], u_t, param)
            states[:, t + 1] = onp.asarray(x_next).astype(float).flatten()

        theta_lookup = onp.zeros(self.config.TK + 1, dtype=float)

        for t in range(1, self.config.TK + 1):
            theta_lookup[t] = self.look_theta.query_near_prev(
                states[0, t],
                states[1, t],
                theta_lookup[t - 1],
                k_neighbors=50,
                forward_only=True,
                max_forward_step=8.0,
            )

        theta_unwrap = onp.zeros_like(theta_lookup)
        theta_unwrap[0] = theta_lookup[0]
        for t in range(1, self.config.TK + 1):
            prev = theta_unwrap[t - 1]
            cand = theta_lookup[t]
            delta = cand - prev
            delta_wrapped = (delta + 0.5 * self.track_length) % self.track_length - 0.5 * self.track_length
            theta_unwrap[t] = prev + delta_wrapped

        theta_arr[:] = theta_unwrap
        for t in range(self.config.TK):
            vi_arr[t] = (theta_arr[t + 1] - theta_arr[t]) / self.DTK

        init_sol = onp.zeros(self.n_states + self.n_controls + self.n_theta + self.n_vi, dtype=float)
        idx = 0
        init_sol[idx:idx + self.n_states] = states.T.reshape(-1)
        idx += self.n_states
        init_sol[idx:idx + self.n_controls] = controls.T.reshape(-1)
        idx += self.n_controls
        init_sol[idx:idx + self.n_theta] = theta_arr
        idx += self.n_theta
        init_sol[idx:idx + self.n_vi] = vi_arr

        return init_sol

    def mpc_prob_solve(self, init_state, param, theta0):
        init_state = onp.asarray(init_state, dtype=float).copy()
        param = onp.asarray(param, dtype=float)

        if self.init_sol is not None and onp.any(self.init_sol != 0):
            prev_yaw       = self.init_sol[3]
            diff           = init_state[3] - prev_yaw
            init_state[3] -= onp.round(diff / (2.0 * onp.pi)) * 2.0 * onp.pi

        if self.init_sol is None:
            self.init_sol = self.get_initial_guess(init_state, param, theta0)

        ca_para = onp.concatenate([
             init_state,
            [theta0],
             param
        ])

        sol = self.solver(
                x0  = self.init_sol,
                lbx = self.lbx,
                ubx = self.ubx,
                lbg = self.lbg,
                ubg = self.ubg,
                p   = ca_para)

        solver_stats   = self.solver.stats()
        is_successful  = solver_stats['success']
        status_message = solver_stats['return_status']

        return sol['x'].full().flatten(), is_successful

    def MPCC_Control(self, init_state, param, theta0):
        init_state = init_state[:self.config.NXK]
        opt_sol, status = self.mpc_prob_solve(init_state, param, theta0)

        if not status:
            ctrl_input = self.u_his
            ref_path_x = onp.zeros(self.config.TK + 1)
            ref_path_y = onp.zeros(self.config.TK + 1)
            pred_x     = onp.zeros(self.config.TK + 1)
            pred_y     = onp.zeros(self.config.TK + 1)
        else:
            idx = 0
            states_opt     = opt_sol[idx:idx + self.n_states].reshape((self.config.TK + 1, self.config.NXK)).T
            idx           += self.n_states
            ctrl_input_opt = opt_sol[idx:idx + self.n_controls].reshape((self.config.TK, self.config.NU)).T
            idx           += self.n_controls
            theta_opt      = opt_sol[idx:idx + self.n_theta]

            yaw_offset = float(jnp.round(states_opt[3, 0] / (2.0 * jnp.pi)) * 2.0 * jnp.pi)
            for t in range(self.config.TK + 1):
                opt_sol[t * self.config.NXK + 3] -= yaw_offset
            self.init_sol = opt_sol

            self.u_his = ctrl_input_opt[:, 0]
            ctrl_input = ctrl_input_opt[:, 0]

            ref_path_x = onp.zeros(self.config.TK + 1)
            ref_path_y = onp.zeros(self.config.TK + 1)
            for t in range(self.config.TK + 1):
                theta_t = (theta_opt[t] - self.theta_min) % self.track_length + self.theta_min
                ref_path_x[t], ref_path_y[t] = lookup_xy(theta_t)

            pred_x = states_opt[0, :]
            pred_y = states_opt[1, :]

        return ctrl_input, ref_path_x, ref_path_y, pred_x, pred_y

    def mpc_prob_init(self):
        xk      = ca.MX.sym('xk', self.config.NXK, self.config.TK + 1)
        uk      = ca.MX.sym('uk', self.config.NU, self.config.TK)
        theta_k = ca.MX.sym('theta_k', self.config.TK + 1)
        vik     = ca.MX.sym('vik', self.config.TK)

        x0k    = ca.MX.sym('x0k', self.config.NXK)
        theta0 = ca.MX.sym('theta0')
        param  = ca.MX.sym('param', self.config.num_param)

        theta_grid = jnp.asarray(theta, dtype=float)
        x_grid = jnp.asarray(x, dtype=float)
        y_grid = jnp.asarray(y, dtype=float)
        phi_grid = jnp.unwrap(jnp.asarray([lookup_phi(t) for t in theta_grid]))

        order = jnp.argsort(theta_grid)
        theta_grid = theta_grid[order]
        x_grid = x_grid[order]
        y_grid = y_grid[order]
        phi_grid = phi_grid[order]

        mask       = jnp.ones_like(theta_grid, dtype=bool)
        mask       = mask.at[1:].set(theta_grid[1:] > theta_grid[:-1])
        theta_grid = theta_grid[mask]
        x_grid     = x_grid[mask]
        y_grid     = y_grid[mask]
        phi_grid   = phi_grid[mask]

        L = float(self.track_length)

        span = theta_grid[-1] - theta_grid[0]
        if jnp.isclose(span, L, rtol=0.0, atol=1e-8 * max(1.0, L)):
            theta_grid = theta_grid[:-1]
            x_grid = x_grid[:-1]
            y_grid = y_grid[:-1]
            phi_grid = phi_grid[:-1]

        theta_ext = jnp.concatenate([theta_grid - L, theta_grid, theta_grid + L])
        x_ext     = jnp.concatenate([x_grid, x_grid, x_grid])
        y_ext     = jnp.concatenate([y_grid, y_grid, y_grid])
        phi_ext   = jnp.concatenate([phi_grid - 2.0 * jnp.pi, phi_grid, phi_grid + 2.0 * jnp.pi])

        self.ref_x_fun   = ca.interpolant('ref_x_fun', 'bspline', [onp.asarray(theta_ext)], onp.asarray(x_ext))
        self.ref_y_fun   = ca.interpolant('ref_y_fun', 'bspline', [onp.asarray(theta_ext)], onp.asarray(y_ext))
        self.ref_phi_fun = ca.interpolant('ref_phi_fun', 'bspline', [onp.asarray(theta_ext)], onp.asarray(phi_ext))

        objective = 0.0
        constraints = []
        lbg = []
        ubg = []

        for t in range(self.config.TK):
            x_next = self.euler(xk[:, t], uk[:, t], param)
            constraints.append(xk[:, t + 1] - x_next)
            lbg.extend([0.0] * self.config.NXK)
            ubg.extend([0.0] * self.config.NXK)

        for t in range(self.config.TK):
            theta_next = theta_k[t] + self.DTK * vik[t]
            constraints.append(theta_k[t + 1] - theta_next)
            lbg.append(0.0)
            ubg.append(0.0)

        for t in range(self.config.TK + 1):
            theta_t = ca.fmod(theta_k[t] - self.theta_min, self.track_length) + self.theta_min
            x_ref = self.ref_x_fun(theta_t)
            y_ref = self.ref_y_fun(theta_t)
            phi_t = self.ref_phi_fun(theta_t)
            sin_phi_t = ca.sin(phi_t)
            cos_phi_t = ca.cos(phi_t)

            dx = xk[0, t] - x_ref
            dy = xk[1, t] - y_ref

            dxy = ca.sqrt(dx**2 + dy**2)
            constraints.append(dxy)
            lbg.append(0.0)
            ubg.append(3.0)

            e_c = sin_phi_t * dx - cos_phi_t * dy
            e_l = -cos_phi_t * dx - sin_phi_t * dy
            objective += self.q_contour * e_c ** 2
            objective += self.q_lag * e_l ** 2

        for t in range(self.config.TK):
            objective += -self.q_theta * vik[t]

        for t in range(self.config.TK):
            p_u_1 = uk[0, t]
            p_u_2 = uk[1, t]
            p_vi = vik[t]
            p_u = ca.vertcat(p_u_1, p_u_2, p_vi)
            objective += p_u.T @ self.config.Rk_ca @ p_u

        for t in range(self.config.TK - 1):
            du_1 = uk[0, t + 1] - uk[0, t]
            du_2 = uk[1, t + 1] - uk[1, t]
            dvi = vik[t + 1] - vik[t]
            du = ca.vertcat(du_1, du_2, dvi)
            objective += du.T @ self.config.Rdk_ca @ du

        constraints.append(xk[:, 0] - x0k)
        lbg.extend([0.0] * self.config.NXK)
        ubg.extend([0.0] * self.config.NXK)

        constraints.append(theta_k[0] - theta0)
        lbg.append(0.0)
        ubg.append(0.0)

        g = ca.vertcat(*constraints)

        opt_variables = ca.vertcat(
            ca.reshape(xk, -1, 1),
            ca.reshape(uk, -1, 1),
            theta_k,
            vik
        )

        opt_params = ca.vertcat(
            x0k,
            theta0,
            param
        )

        nlp = {
            'x': opt_variables,
            'f': objective,
            'g': g,
            'p': opt_params
        }

        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 5000,
            'ipopt.tol': 1e-2,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.mu_strategy': 'adaptive',
            'print_time': 0,
        }

        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        self.n_states   = self.config.NXK * (self.config.TK + 1)
        self.n_controls = self.config.NU * self.config.TK
        self.n_theta    = self.config.TK + 1
        self.n_vi       = self.config.TK

        self.lbx = []
        self.ubx = []

        self.lbx.extend([
            self.config.MIN_POS_X,
            self.config.MIN_POS_Y,
            self.config.MIN_SPEED,
            -jnp.inf,
            self.config.MIN_SPEED_LAT,
            -jnp.inf,
            self.config.MIN_STEER
        ] * (self.config.TK + 1))
        self.ubx.extend([
            self.config.MAX_POS_X,
            self.config.MAX_POS_Y,
            self.config.MAX_SPEED,
            jnp.inf,
            self.config.MAX_SPEED_LAT,
            jnp.inf,
            self.config.MAX_STEER
        ] * (self.config.TK + 1))

        self.lbx.extend([
            self.config.MAX_DECEL * self.MASS,
            -self.config.MAX_STEER_V
        ] * self.config.TK)
        self.ubx.extend([
            self.config.MAX_ACCEL * self.MASS,
            self.config.MAX_STEER_V
        ] * self.config.TK)

        self.lbx.extend([self.config.MIN_THETA] * (self.config.TK + 1))
        self.ubx.extend([self.config.MAX_THETA] * (self.config.TK + 1))

        self.lbx.extend([self.config.MIN_VI] * self.config.TK)
        self.ubx.extend([self.config.MAX_VI] * self.config.TK)

        self.lbg = lbg
        self.ubg = ubg

        self.init_sol = onp.zeros((self.n_states + self.n_controls + self.n_theta + self.n_vi), dtype=float)
