# load required libraries 
import time
import numpy as np


def inner(A, B):
    """Entrywise inner product <A, B> = sum_ij A_ij B_ij (= Tr(A^T B))."""
    return float(np.sum(A * B))


def norm(A):
    """Euclidean / Frobenius norm."""
    return np.sqrt(inner(A, A))


def conjugate_gradient(hvp, g, eta, max_cg, project, curv_eps=1e-12):
    """Approximately solve H v = -g by CG, using only v -> H v."""
    v = np.zeros_like(g)
    r = -g.copy()                 # residual r = -g - H v, with v = 0
    p = r.copy()                  # first search direction
    rr = inner(r, r)
    g_norm = np.sqrt(rr)
    cg_tol = eta * g_norm         # stopping rule: ||r|| <= eta ||g||

    for j in range(max_cg):
        Hp = project(hvp(p))      # project to remove round-off drift out of the gauge subspace
        pHp = inner(p, Hp)

        # Safeguard 1: negative or near-zero curvature along p.
        # Return the step built so far, or steepest descent if this is the first direction.
        if pHp <= curv_eps * inner(p, p):
            if j == 0:
                return -g.copy(), j
            return v, j

        a = rr / pHp              # CG step length (not the line search alpha)
        v = v + a * p
        r = r - a * Hp
        rr_new = inner(r, r)
        if np.sqrt(rr_new) <= cg_tol:
            return v, j + 1
        p = r + (rr_new / rr) * p
        rr = rr_new

    return v, max_cg


def newton_cg(model, theta0, tol=1e-6, max_outer=100, max_cg=200,
              eta_max=0.5, c=1e-4, beta=0.5, max_backtracks=50,
              curv_eps=1e-12):
    """Minimize model.objective by Newton-CG with backtracking Armijo."""
    hvp = model.hvp
    project = model.project
    model.reset_counters()
    total_cg = 0
    theta = np.array(theta0, dtype=float)
    theta = project(theta)    # set gauge

    history = {"objective": [], "grad_norm": [], "cg_iters": [], "hvp": [],
               "time": [], "alpha": []}
    status = "max_outer reached"

    t_start = time.perf_counter()
    L = model.objective(theta)

    for t in range(max_outer + 1):
        # Gradient at the current point. This also caches Z (or s) for the HVPs.
        g = model.gradient(theta)
        g_norm = norm(g)

        # History at the start of outer iteration t (t = 0 is the initial point).
        history["objective"].append(L)
        history["grad_norm"].append(g_norm)
        history["cg_iters"].append(total_cg)
        history["hvp"].append(model.n_hvp)
        history["time"].append(time.perf_counter() - t_start)

        # Outer stopping rule.
        if g_norm <= tol:
            status = "converged"
            break
        if t == max_outer:
            break

        # Inner CG on H v = -g.
        eta = min(eta_max, np.sqrt(g_norm))
        v, cg_its = conjugate_gradient(
            hvp, g, eta, max_cg, project=project, curv_eps=curv_eps)
        total_cg += cg_its
        v = project(v)        # keep the step on the gauge

        # Safeguard 2: v must be a descent direction.
        slope = inner(g, v)
        if slope >= 0.0:
            v = -g
            slope = -g_norm ** 2

        # Backtracking Armijo line search (objective calls only).
        alpha = 1.0
        accepted = False
        for _ in range(max_backtracks + 1):
            L_trial = model.objective(theta + alpha * v)
            if L_trial <= L + c * alpha * slope:
                accepted = True
                break
            alpha *= beta

        # no acceptable step
        if not accepted:
            status = "line search failed"
            break

        theta = theta + alpha * v
        L = L_trial
        history["alpha"].append(alpha)

    info = {
        "status": status, "objective": L, "grad_norm": g_norm,
        "outer_iters": len(history["objective"]) - 1,
        "total_cg_iters": total_cg,
        "n_obj": model.n_obj, "n_grad": model.n_grad, "n_hvp": model.n_hvp,
        "time": time.perf_counter() - t_start,
        "history": history,
    }
    return theta, info