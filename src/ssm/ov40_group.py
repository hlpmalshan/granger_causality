"""40C-only monotone FISTA for the frozen standardized row objective."""
from src.utils.ov40_environment import configure
configure()
import numpy as np
from numba import njit
from src.ssm.pm40_group import groups, standardized
from src.ssm.pm40_moments import recurrent_statistics
configure()


@njit(cache=True)
def _prox(point, columns, threshold):
    result = point.copy()
    for group in columns:
        norm = np.sqrt(np.sum(point[group] ** 2))
        factor = max(0., 1. - threshold / norm) if norm > 0 else 0.
        result[group] *= factor
    return result


@njit(cache=True)
def _value(x, matrix, cross, columns, penalty, constant):
    result = .5 * (x @ (matrix @ x)) - cross @ x + constant
    for group in columns:
        result += penalty * np.sqrt(np.sum(x[group] ** 2))
    return result


@njit(cache=True)
def _iterate(matrix, cross, columns, penalty, constant, x, y, momentum, L, certificate_L, value, budget, pg_tol, obj_tol):
    for iteration in range(1, budget + 1):
        for attempt in range(48):
            grad = matrix @ y - cross
            candidate = _prox(y - grad / L, columns, penalty / L)
            delta = candidate - y
            # Exact smooth quadratic majorization with no objective subtraction.
            if delta @ (matrix @ delta) <= L * (delta @ delta):
                new_value = _value(candidate, matrix, cross, columns, penalty, constant)
                if np.isfinite(new_value) and new_value <= value:
                    break
                if momentum > 1.:
                    y, momentum = x.copy(), 1.
                    continue
            L *= 2.
        else:
            return x, y, momentum, L, value, iteration, np.inf, np.inf, np.inf, False, False
        change = np.max(np.abs(candidate - x))
        relative = abs(new_value - value) / (1. + abs(value))
        gradient = matrix @ candidate - cross
        pg = np.linalg.norm(candidate - _prox(candidate - gradient / certificate_L, columns, penalty / certificate_L)) / (1. + np.linalg.norm(candidate))
        if (y - candidate) @ (candidate - x) > 0.:
            y, momentum = candidate.copy(), 1.
        else:
            next_momentum = .5 * (1. + np.sqrt(1. + 4. * momentum**2))
            y = candidate + ((momentum - 1.) / next_momentum) * (candidate - x)
            momentum = next_momentum
        x, value = candidate, new_value
        if pg < pg_tol and relative < obj_tol:
            return x, y, momentum, L, value, iteration, change, relative, pg, True, True
    return x, y, momentum, L, value, iteration, change, relative, pg, False, True


def solve_row(G, h, group, ridge, old, gamma, N, q, numeric, guard=None):
    gram, cross, scale = standardized(G, h, numeric['lambda_fraction'])
    warm = old * scale
    columns = np.asarray(group, dtype=np.int64)
    penalty = numeric['lambda_fraction'] * max((np.linalg.norm(cross[g]) for g in group), default=0.)
    proximal = gamma * q / (N * scale**2)
    matrix = np.ascontiguousarray(gram + np.diag(ridge + proximal))
    shifted = cross + proximal * warm
    constant = float(.5 * np.dot(proximal, warm**2))
    L = float(np.linalg.eigvalsh(matrix)[-1])
    certificate_L = L
    initial = float(_value(warm, matrix, shifted, columns, penalty, constant))
    if not np.isfinite(initial) or not np.isfinite(L) or L <= 0:
        raise FloatingPointError('Nonfinite 40C inner objective or invalid Lipschitz bound')
    x, y, momentum, value = warm, warm.copy(), 1., initial
    settings = numeric['inner_rescue']
    total = 0
    while total < settings['hard_iterations']:
        if guard:
            guard()
        count = min(256, settings['hard_iterations'] - total)
        x,y,momentum,L,value,it,change,relative,pg,converged,valid = _iterate(
            matrix,shifted,columns,penalty,constant,x,y,momentum,L,certificate_L,value,count,
            min(settings['pg_tolerance'],settings['polish_pg_tolerance']),
            min(settings['objective_tolerance'],settings['polish_objective_tolerance']))
        total += it
        if converged or not valid:
            break
    gradient = matrix @ x - shifted
    kkt = gradient.copy()
    for group_index in group:
        size = np.linalg.norm(x[group_index])
        if size > 0:
            kkt[group_index] += penalty * x[group_index] / size
        else:
            norm = np.linalg.norm(gradient[group_index])
            kkt[group_index] *= max(0., 1. - penalty / norm) if norm else 0.
    return x / scale, dict(iterations=total,initial_objective=initial,final_objective=float(value),
        relative_objective_change=float(relative),maximum_coefficient_change=float(change),
        coefficient_change_below_1e_7=bool(change<numeric['solver_tolerance']),
        pg_residual=float(pg),kkt_residual=float(np.linalg.norm(kkt)),
        active_group_count=sum(bool(np.any(x[g])) for g in group),step_size=1./L,lipschitz=L,certificate_lipschitz=certificate_L,
        finite_monotone=bool(valid and np.isfinite(x).all()),converged=bool(converged and valid),
        soft_iteration_warning=total>=settings['soft_iterations'],lambda_effective=float(penalty))


def candidate(param, moments, arm, numeric, guard=None, diagnostic=None):
    p,m,_ = param['A'].shape
    N = moments['N_eff']
    S,H = recurrent_statistics(moments,param['Theta'])
    G,cross = S/N,H/N
    old = np.hstack(param['A'])
    out = np.empty_like(old)
    ridge = np.full(p*m,numeric['ridge_A'])
    for target in range(m):
        q = float(param['Q'][target,target])
        gamma = 0. if arm=='A' else numeric['gamma_fraction']*float(np.trace(S))/(p*m*q)
        group = groups(p,m,target)
        for attempt in range(numeric['maximum_trust_doublings']+1):
            beta,record = solve_row(G,cross[target],group,ridge,old[target],gamma,N,q,numeric,guard)
            movement = float(np.linalg.norm(beta-old[target])/(1.+np.linalg.norm(old[target])))
            trust = arm=='A' or movement<=numeric['trust_radius']
            record.update(target=target,trust_doublings=attempt,gamma=gamma,normalized_row_movement=movement,
                          accepted=bool(record['converged'] and trust))
            if diagnostic:
                diagnostic(record)
            if not record['converged']:
                raise RuntimeError(f"40C inner solve failed for row {target} after {record['iterations']} iterations (PG {record['pg_residual']:.3g})")
            if trust:
                out[target] = beta
                break
            gamma *= 2.
        else:
            raise RuntimeError(f'40C trust condition unresolved for row {target}')
    return np.asarray(np.split(out,p,axis=1))
