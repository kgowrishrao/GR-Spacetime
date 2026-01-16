#Use this for Bardeen with NO Horizon. Do not use for Kerr

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import pandas as pd

import argparse

from tqdm import tqdm


LAMBDA_SHORT = 700
LAMBDA_LONG  = 2000

RTOL = 1e-8
ATOL = 1e-10
MAX_STEP = 0.5


def bardmass(r, g):
    return r**3 / (r**2 + g**2)**1.5

def metcov(r, th, a, g):
    sin2 = np.sin(th)**2
    cos2 = np.cos(th)**2
    Sigma = r*r + a*a*cos2

    m = 1.0 if g == 0.0 else bardmass(r, g)
    Delta = r*r - 2*m*r + a*a

    g_cov = np.zeros((4,4))
    g_cov[0,0] = -(1 - 2*m*r/Sigma)
    g_cov[0,3] = -2*a*m*r*sin2/Sigma
    g_cov[3,0] = g_cov[0,3]
    g_cov[1,1] = Sigma/Delta
    g_cov[2,2] = Sigma
    g_cov[3,3] = sin2*(r*r + a*a + 2*a*a*m*r*sin2/Sigma)
    return g_cov

def metinv(r, th, a, g):
    sin2 = np.sin(th)**2
    cos2 = np.cos(th)**2
    Sigma = r*r + a*a*cos2

    m = 1.0 if g == 0.0 else bardmass(r, g)
    Delta = r*r - 2*m*r + a*a

    ginv = np.zeros((4,4))
    ginv[0,0] = -((r*r + a*a)**2 - a*a*Delta*sin2)/(Sigma*Delta)
    ginv[0,3] = -2*a*m*r/(Sigma*Delta)
    ginv[3,0] = ginv[0,3]
    ginv[1,1] = Delta/Sigma
    ginv[2,2] = 1.0/Sigma
    ginv[3,3] = (Delta - a*a*sin2)/(Sigma*Delta*sin2)
    return ginv


def zamotet(r, th, a, g):
    g_cov = metcov(r, th, a, g)
    g_inv = metinv(r, th, a, g)

    alpha = 1.0 / np.sqrt(-g_inv[0, 0])
    omega = -g_cov[0, 3] / g_cov[3, 3]

    e_t  = np.array([1/alpha, 0, 0, omega/alpha])
    e_r  = np.array([0, np.sqrt(g_inv[1,1]), 0, 0])
    e_th = np.array([0, 0, np.sqrt(g_inv[2,2]), 0])
    e_ph = np.array([0, 0, 0, 1/np.sqrt(g_cov[3,3])])
    return e_t, e_r, e_th, e_ph



def georhs(lmbda, Y, a, g):
    r, th = Y[1], Y[2]
    p = Y[4:]

    ginv = metinv(r, th, a, g)
    dx = ginv @ p

    eps = 1e-5
    dp = np.zeros(4)

    g_p = metinv(r + eps, th, a, g)
    g_m = metinv(r - eps, th, a, g)
    dp[1] = -0.5 * p @ ((g_p - g_m)/(2*eps)) @ p

    return np.concatenate([dx, dp])



def kerrhrzevnt(lmbda, Y, a, g):
    if g != 0.0:
        return 1.0
    r = Y[1]
    r_plus = 1.0 + np.sqrt(1.0 - a*a)
    return r - (r_plus + 1e-3)

kerrhrzevnt.terminal = True
kerrhrzevnt.direction = -1



def initcond(b, a, g, eps=0.0):
    r0, th0, ph0 = 500.0, np.pi/2, np.pi
    alpha = (b + eps) / r0
    if abs(alpha) >= 1:
        return None

    e_t, e_r, e_th, e_ph = zamotet(r0, th0, a, g)
    k_hat = np.array([1.0, -np.cos(alpha), 0.0, np.sin(alpha)])
    p_contra = k_hat[0]*e_t + k_hat[1]*e_r + k_hat[3]*e_ph

    g_cov = metcov(r0, th0, a, g)
    p_cov = g_cov @ p_contra

    return np.array([0.0, r0, th0, ph0,
                     p_cov[0], p_cov[1], p_cov[2], p_cov[3]])



def gettrajstats(sol):
    r, ph = sol.y[1], sol.y[3]
    p_r = sol.y[5]
    lam = sol.t

    stats = {}
    stats["lambda_total"] = lam[-1] - lam[0]
    stats["r_min"] = r.min()
    stats["num_turns"] = (ph[-1] - ph[0]) / (2*np.pi)
    stats["dwell_time"] = np.ptp(lam[r < 5.0]) if np.any(r < 5.0) else 0.0
    stats["min_abs_p_r"] = np.min(np.abs(p_r))
    stats["phi_frac"] = (ph[-1] / (2*np.pi)) % 1.0
    stats["criticality"] = 1.0 / (stats["min_abs_p_r"] + 1e-12)
    stats["terminated_by"] = "horizon" if sol.status == 1 else "lambda_max"
    return stats



def runsim(a=0.6, g=1.0):
    impact_params = np.concatenate([
        np.linspace(-8, -3, 1000),
        np.linspace(-3, 3, 100000),
        np.linspace(3, 8, 1000)
    ])

    all_stats = []

    print("Project admin:GKRao-gk.rao@manipal.edu. Please DO NOT terminate or turnoff computer \n")
    for b in tqdm(
        impact_params,
        desc=f"Integrating geodesics (a={a}, g={g})",
        unit="traj",
        ncols=90
    ):
        eps = np.random.uniform(-1e-14, 1e-14)
        Y0 = initcond(b, a, g, eps)
        if Y0 is None:
            continue

        sol = solve_ivp(
            georhs, [0, LAMBDA_SHORT], Y0,
            args=(a, g), events=[kerrhrzevnt],
            rtol=RTOL, atol=ATOL, max_step=MAX_STEP
        )

        stats = gettrajstats(sol)

        is_chaotic = (abs(stats["num_turns"]) > 3 and
                      stats["terminated_by"] != "horizon")

        if is_chaotic:
            sol2 = solve_ivp(
                georhs, [sol.t[-1], LAMBDA_LONG], sol.y[:, -1],
                args=(a, g), events=[kerrhrzevnt],
                rtol=RTOL, atol=ATOL, max_step=MAX_STEP
            )
            sol.t = np.concatenate([sol.t, sol2.t[1:]])
            sol.y = np.hstack([sol.y, sol2.y[:, 1:]])
            stats = gettrajstats(sol)

        stats.update({"b": b, "a": a, "g": g, "eps": eps})
        all_stats.append(stats)

    df = pd.DataFrame(all_stats)

    
    ref = df.loc[df["terminated_by"] != "horizon", "lambda_total"].min()
    df["delta_lambda"] = df["lambda_total"] - ref
    

    outfile = (
    f"trajectory_stats_Kerr_a{a:.3f}.csv"
    if g == 0.0
    else f"trajectory_stats_Bardeen_a{a:.3f}_g{g:.3f}.csv"
    )
    df.to_csv(outfile, index=False)
    print(f"Saved RNG-ready trajectory stats → {outfile}")



def parseargs():
    parser = argparse.ArgumentParser(
        description="RNG from Kerr / Bardeen photon trajectory mapping"
    )

    parser.add_argument(
        "--a",
        type=float,
        default=0.6,
        help="Spin parameter a (0 <= a <= 1)"
    )

    parser.add_argument(
        "--g",
        type=float,
        default=1.0,
        help="Magnetic charge g (g=0 -> Kerr, g!=0 -> Bardeen)"
    )

    return parser.parse_args()





#runsim(a=0.6, g=0.0)
#runsim(a=0.6, g=1.1)

if __name__ == "__main__":
    args = parseargs()
    if args.g == 0:
        print("Warning: This code is not intended for pure Kerr g=0 case. Use other code")
    else:
        runsim(a=args.a, g=args.g)
