# extrema_distance_sphere_quick.py
import os
import sys
import time
import numpy as np
import math
import matplotlib
matplotlib.use('Agg')   # headless-safe backend
import matplotlib.pyplot as plt
from scipy.special import sph_harm

# ----------------- User-configurable parameters -----------------
OUTFILE = 'extrema_distance_vs_estimate.png'
L_MAX = 30                 # max l to evaluate
REALIZATIONS_PER_L = 10    # quick preview: set to 50 for full run (slower)
THETA_N = 120              # grid resolution in theta
PHI_N = 240                # grid resolution in phi
RANDOM_SEED = 12345
# ----------------------------------------------------------------

np.random.seed(RANDOM_SEED)

print("CWD:", os.getcwd())
print("Starting run:", time.asctime())
print("Parameters: L_MAX={}, realizations_per_l={}, grid={}x{}".format(
    L_MAX, REALIZATIONS_PER_L, THETA_N, PHI_N))

# build grid (theta: 0..pi, phi: 0..2pi)
thetas = np.linspace(0, np.pi, THETA_N)
phis = np.linspace(0, 2*np.pi, PHI_N, endpoint=False)
theta_grid, phi_grid = np.meshgrid(thetas, phis, indexing='xy')  # shape (PHI_N, THETA_N)

# precompute sin/cos for geodesic distance formula
sin_theta = np.sin(theta_grid)
cos_theta = np.cos(theta_grid)

def geodesic_distance(theta1, phi1, theta2, phi2):
    # central angle on unit sphere
    # clamp for numerical safety
    arg = np.sin(theta1)*np.sin(theta2)*np.cos(phi1-phi2) + np.cos(theta1)*np.cos(theta2)
    arg = np.minimum(1.0, np.maximum(-1.0, arg))
    return np.arccos(arg)

def find_local_extrema(field):
    # field shape: (PHI_N, THETA_N)
    pN, tN = field.shape
    maxima = []
    minima = []
    # neighbor offsets (8-neighborhood)
    neigh = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
    for i in range(pN):
        for j in range(tN):
            val = field[i,j]
            is_max = True
            is_min = True
            for di,dj in neigh:
                ni = (i+di) % pN  # wrap phi
                nj = j+dj
                if nj < 0 or nj >= tN:
                    # neighbor outside theta range (poles): treat missing neighbors as not breaking extremum
                    continue
                nval = field[ni, nj]
                if nval >= val:
                    is_max = False
                if nval <= val:
                    is_min = False
                if not is_max and not is_min:
                    break
            if is_max:
                maxima.append((i,j))
            if is_min:
                minima.append((i,j))
    return maxima, minima

def grid_point_coords(idx):
    # idx: (i_phi, j_theta)
    i, j = idx
    return theta_grid[i,j], phi_grid[i,j]

# storage
ls = np.arange(1, L_MAX+1)
delta_emp = np.zeros_like(ls, dtype=float)
delta_se = np.zeros_like(ls, dtype=float)
delta_est = np.pi / np.sqrt(ls*(ls+1.0))
delta_est_alt = np.pi / ls.astype(float)

# main loop
for idx_l, l in enumerate(ls):
    per_real_means = []
    for realization in range(REALIZATIONS_PER_L):
        # random complex coefficients for m=-l..l
        coeffs = (np.random.normal(size=2*l+1) + 1j*np.random.normal(size=2*l+1))
        # build eigenfunction on grid: sum_m coeff_m * Y_lm(theta,phi)
        field = np.zeros_like(theta_grid, dtype=float)
        m_vals = np.arange(-l, l+1)
        for k, m in enumerate(m_vals):
            Y_lm = sph_harm(m, l, phi_grid, theta_grid)  # note order: (m,l,phi,theta)
            field += np.real(coeffs[k] * Y_lm)
        # normalize field (optional)
        field = field - np.mean(field)
        # find extrema
        maxima, minima = find_local_extrema(field)
        if len(maxima) == 0 or len(minima) == 0:
            # fallback: use global max/min
            max_idx = np.unravel_index(np.argmax(field), field.shape)
            min_idx = np.unravel_index(np.argmin(field), field.shape)
            maxima = [max_idx]
            minima = [min_idx]
        # compute nearest-min distance for each maximum
        nearest_dists = []
        for max_idx in maxima:
            th1, ph1 = grid_point_coords(max_idx)
            # compute distances to all minima
            dists = []
            for min_idx in minima:
                th2, ph2 = grid_point_coords(min_idx)
                d = geodesic_distance(th1, ph1, th2, ph2)
                dists.append(d)
            nearest_dists.append(min(dists))
        if len(nearest_dists) == 0:
            per_real_means.append(np.nan)
        else:
            per_real_means.append(float(np.mean(nearest_dists)))
    # aggregate for this l
    arr = np.array(per_real_means)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        delta_emp[idx_l] = np.nan
        delta_se[idx_l] = np.nan
    else:
        delta_emp[idx_l] = arr.mean()
        delta_se[idx_l] = arr.std(ddof=1) / math.sqrt(arr.size)
    if (idx_l+1) % 5 == 0:
        print("Completed l={}/{} (current mean {:.4f})".format(l, L_MAX, delta_emp[idx_l]))

# plotting
plt.figure(figsize=(10,5))
plt.errorbar(ls, delta_emp, yerr=delta_se, fmt='o', label='Empirical mean nearest max→min', capsize=3)
plt.plot(ls, delta_est, '-', label=r'$\pi/\sqrt{l(l+1)}$ (half-wavelength estimate)')
plt.plot(ls, delta_est_alt, '--', label=r'$\pi/l$ (alt estimate)')
plt.xlabel('Degree l')
plt.ylabel('Mean nearest max-min geodesic distance (radians)')
plt.title('Empirical vs half-wavelength estimate (unit sphere)')
plt.legend()
plt.grid(True)

# ratio plot as inset
ax2 = plt.axes([0.58, 0.55, 0.35, 0.33])
ratio = delta_emp / delta_est
ax2.plot(ls, ratio, 's-')
ax2.axhline(1.0, color='k', linestyle='--', linewidth=0.7)
ax2.set_xlabel('l')
ax2.set_ylabel('emp/est')
ax2.grid(True)

plt.tight_layout()
plt.savefig(OUTFILE, dpi=200)
plt.close()
print("Saved plot to:", OUTFILE)
print("Finished run:", time.asctime())
