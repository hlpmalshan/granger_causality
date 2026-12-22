"""Sparse, equation-specific diagnostics for normalized VARX moments."""
import numpy as np
from scipy.stats import rankdata


def sym(a):
    return (a + a.T) * .5


def eig(a, tol):
    values, vectors = np.linalg.eigh(sym(a))
    cutoff = tol * max(np.max(abs(values)), np.finfo(float).tiny)
    if values[0] < -10 * cutoff:
        raise FloatingPointError(f'Non-PSD Gram block: {values[0]:.3g}, cutoff {cutoff:.3g}')
    return values, vectors, values > cutoff


def pinv(a, tol):
    values, vec, keep = eig(a, tol)
    return (vec[:, keep] / values[keep]) @ vec[:, keep].T


def normalized(g, tol):
    d = np.diag(g)
    keep = d > tol * max(d.max(), np.finfo(float).tiny)
    scales = np.zeros_like(d)
    scales[keep] = 1 / np.sqrt(d[keep])
    return g * scales[:, None] * scales, keep


def design(x, phi, p):
    T = len(x)
    return np.column_stack([x[p-k:T-k] for k in range(1,p+1)] + [phi[p:]])


def explicit(x, phi, p):
    z = design(x, phi, p)
    y = x[p:]
    return z.T @ z / len(z), y.T @ z / len(z), y.T @ y / len(z)


def packed(stats):
    n = stats['N_eff']
    u = stats['S_XU']
    return (np.block([[stats['S_XX'], u], [u.T, stats['S_UU']]]) / n,
            np.hstack([stats['S_Xx'].T, stats['S_Ux'].T]) / n, stats['S_xx'] / n)


def fwl(g, h, keep, nuisance, tol):
    c = g[np.ix_(keep, keep)]
    cross = g[np.ix_(keep, nuisance)]
    if len(nuisance):
        projection = cross @ pinv(g[np.ix_(nuisance, nuisance)], tol)
        c = sym(c - projection @ cross.T)
        return c, h[keep] - projection @ h[nuisance]
    return c, h[keep]


def distribution(values):
    values = np.asarray(values)
    if not len(values):
        return dict(count=0)
    q = np.quantile(values, [.5, .9, .95, .99])
    return dict(count=len(values), mean=values.mean(), median=q[0], p90=q[1], p95=q[2],
                p99=q[3], maximum=values.max())


def conditioning(g, tol):
    s, _, keep = eig(g, tol)
    return dict(min_eigenvalue=s[0], max_eigenvalue=s[-1], rank=int(keep.sum()),
                condition=s[-1]/s[0] if keep.all() else np.inf)


def block_pairs(g, groups, tol):
    """Whiten each block on its identifiable subspace, then one batched SVD."""
    within = [eig(g[np.ix_(idx, idx)], tol) for idx in groups]
    basis = [(v[:, k] / np.sqrt(s[k])) @ v[:, k].T for s, v, k in within]
    # Recurrent groups all have p coefficients. Exogenous blocks may differ.
    recurrent = np.asarray(groups[:-1] if len(groups[-1]) != len(groups[0]) else groups)
    n, p = recurrent.shape
    raw = g[np.ix_(recurrent.ravel(), recurrent.ravel())].reshape(n,p,n,p).transpose(0,2,1,3)
    left = np.asarray(basis[:n])
    whitened = left[:, None] @ raw @ left[None, :]
    pair = np.full((len(groups), len(groups)), np.nan)
    pair[:n, :n] = np.linalg.svd(whitened, compute_uv=False)[..., 0]
    if n < len(groups):
        for j in range(n):
            cross = left[j] @ g[np.ix_(groups[j], groups[-1])] @ basis[-1]
            pair[j, -1] = pair[-1, j] = np.linalg.norm(cross, ord=2)
    ranks = np.array([k.sum() for _, _, k in within])
    pair[~(ranks[:, None].astype(bool) & ranks[None, :].astype(bool))] = np.nan
    if np.nanmax(pair, initial=0.) > 1 + 1e-7:
        raise FloatingPointError('Block coherence exceeds one on the retained subspace')
    np.fill_diagonal(pair, np.nan)
    return pair, within


def score_blocks(pressure, groups, within, epsilon):
    values = []
    for idx, (s,v,_) in zip(groups, within):
        z = pressure[idx]
        score = np.sqrt(np.sum((z @ v)**2 / (np.maximum(s, 0) + epsilon)))
        values.append((score, np.linalg.norm(z)))
    return np.asarray(values)


def separation(values, active):
    if not active.any() or active.all():
        return np.nan, np.nan
    a, b = values[active], values[~active]
    auc = (rankdata(values)[active].sum() - len(a)*(len(a)+1)/2)/(len(a)*len(b))
    return auc, np.min(a) - np.max(b)


def top(scores, count):
    return np.argsort(-scores, kind='stable')[:count]


def cross_diagnostics(g, references, active, groups, pair, within,
                      strengths, raw, tol, rng, random_count, identity):
    cross = len(groups)
    ac = np.flatnonzero(active)
    ic = np.flatnonzero(~active)
    estimated = np.sort(top(strengths, len(ac)))
    max_mu = np.full(cross, np.nan)
    if len(ac):
        links = pair[np.ix_(ic, ac)]
        max_mu[ic] = np.max(np.where(np.isfinite(links), links, -np.inf), axis=1)
        max_mu[~np.isfinite(max_mu)] = np.nan
    categories = {'active-active':pair[np.ix_(ac, ac)][np.triu_indices(len(ac), 1)],
                  'active-inactive':pair[np.ix_(ac, ic)].ravel(),
                  'inactive-inactive':pair[np.ix_(ic, ic)][np.triu_indices(len(ic), 1)]}
    block = []
    for name, sample in categories.items():
        sample = sample[np.isfinite(sample)]
        hist = np.histogram(sample, bins=np.linspace(0, 1+1e-7, 51))[0]
        block.append(dict(identity, category=name, histogram=hist, **distribution(sample)))
    restricted = []
    support = {'true':ac, 'estimated':estimated, 'union':np.union1d(ac,estimated)}
    for j in range(random_count):
        support[f'random_{j}'] = np.sort(rng.choice(cross, len(estimated), replace=False))
    if len(ac) and np.isfinite(max_mu).any():
        i, a = np.unravel_index(np.nanargmax(pair[np.ix_(ic,ac)]), (len(ic),len(ac)))
        support['coherent_pair'] = [ac[a],ic[i]]
    ng, _ = normalized(g, tol)
    for name, selected in support.items():
        if not len(selected):
            continue
        idx = np.concatenate([groups[j] for j in selected])
        stats = conditioning(g[np.ix_(idx,idx)], tol)
        norm = conditioning(ng[np.ix_(idx,idx)], tol)
        restricted.append(dict(identity, support=name, size=len(selected),
            sources=','.join(str(identity['sources'][j]) for j in selected),
            **stats, **{f'normalized_{k}':v for k,v in norm.items()},
            identity_deviation=max(abs(norm['min_eigenvalue']-1), abs(norm['max_eigenvalue']-1))))
    epsilon = tol * max(np.diag(g).max(), np.finfo(float).tiny)
    pressure_rows = []
    for ref, p in references.items():
        scores = score_blocks(p, groups, within, epsilon)
        auc, margin = separation(scores[:,0], active)
        ids = np.arange(cross)
        pressure_rows.extend(dict(identity, reference=ref, source=identity['sources'][j],
            active=bool(active[j]), estimated=bool(j in estimated), estimated_strength=strengths[j],
            max_active_coherence=max_mu[j], score=scores[j,0], raw_score=scores[j,1],
            score_AUROC=auc, score_margin=margin, epsilon=epsilon,
            energy_retained=np.trace(g[np.ix_(groups[j],groups[j])])/raw[j] if raw[j]>0 else np.nan)
            for j in ids)
    return block, restricted, pressure_rows, estimated


def diagnose(rep, current, truth, mask, tol, seed, random_count):
    g, h, k = rep
    eig(np.block([[g,h.T],[h,k]]), tol)
    p, m, _ = truth['A'].shape
    idx = np.arange(p*m).reshape(p,m).T
    exo = np.arange(p*m, len(g)).reshape(-1, 4)
    ex = exo.ravel()
    wg = np.hstack([np.hstack(current['A']), current['Theta'].reshape(m,-1)])
    wt = np.hstack([np.hstack(truth['A']), truth['Theta'].reshape(m,-1)])
    all_groups = list(idx) + list(exo)
    # The historical simulation has one TRF input. Fail explicitly if its layout changes.
    if len(exo) != 1:
        raise ValueError('41A expects the frozen single-input TRF')
    pairs, ranks = block_pairs(g, all_groups, tol)
    all_exog = np.arange(p*m)
    gg, _ = fwl(g, h[0], all_exog, ex, tol)
    e_pairs, e_ranks = block_pairs(gg, list(idx), tol)
    gn, valid = normalized(g,tol)
    paired = np.abs(gn[np.ix_(valid,valid)])
    upper = paired[np.triu_indices(len(paired),1)]
    scalar = [dict(target=-1, fwl='AUGMENTED', **distribution(upper),
                   histogram=np.histogram(upper,bins=np.linspace(0,1+1e-7,51))[0],
                   excluded=','.join(map(str,np.flatnonzero(~valid))))]
    raw_variance = np.array([np.trace(g[np.ix_(v,v)]) for v in idx])
    out = dict(scalar=scalar, blocks=[], restricted=[], pressure=[], group_rank=[])
    estimated_mask = np.zeros_like(mask)
    for target in range(m):
        sources = np.delete(np.arange(m),target)
        ci = idx[sources].ravel()
        ix = np.arange(len(ci)).reshape(-1,p)
        ii = np.ix_(sources,sources)
        active = mask[target,sources]
        for mode, nuisance in [('RAW',[]), ('EXOG',ex), ('SELF',idx[target]),
                               ('BOTH',np.r_[idx[target],ex])]:
            # Use the adjacent block coefficients only after profiling its nuisance.
            if mode == 'EXOG':
                c = gg[np.ix_(ci,ci)]
                pair, within = e_pairs[ii], [e_ranks[i] for i in sources]
            else:
                c,_ = fwl(g,h[target],ci,nuisance,tol)
                pair, within = (pairs[ii], [ranks[i] for i in sources]) if mode=='RAW' else block_pairs(c,list(ix),tol)
            identity = dict(target=target, fwl=mode, sources=sources)
            strength = np.linalg.norm(current['A'][:,target,sources],axis=0)
            # RAW pressure is the cross slice of the full augmented residual.
            # EXOG and SELF retain the other unprofiled nuisance at the reference value.
            nidx = np.asarray(nuisance,dtype=int)
            nuisance_projection = (g[np.ix_(ci,nidx)] @ pinv(g[np.ix_(nidx,nidx)],tol)
                                   if len(nidx) else np.empty((len(ci),0)))
            def pressure(w):
                rhs = h[target] - g @ w
                return rhs[ci] - nuisance_projection @ rhs[nidx]
            true_support = np.r_[idx[sources[active]].ravel(),idx[target],ex]
            oracle_ref = np.zeros(len(g))
            oracle_ref[true_support] = pinv(g[np.ix_(true_support,true_support)],tol) @ h[target,true_support]
            refs = {'CURRENT':pressure(wg[target]),'TRUE':pressure(wt[target]),
                    'TRUE_SUPPORT_FIT':pressure(oracle_ref)}
            cross = cross_diagnostics(c,refs,active,list(ix),
                pair,within,strength,raw_variance[sources],tol,np.random.default_rng([seed,target]),
                random_count,identity)
            blocks, restricted, pressure_rows, chosen = cross
            if mode=='RAW':
                estimated_mask[target,sources[chosen]] = True
                for name, sample in [('self-active',pairs[target,sources[active]]),
                                     ('self-inactive',pairs[target,sources[~active]]),
                                     ('exog-self',pairs[-1,[target]]),
                                     ('exog-active',pairs[-1,sources[active]]),
                                     ('exog-inactive',pairs[-1,sources[~active]])]:
                    sample = sample[np.isfinite(sample)]
                    blocks.append(dict(identity,category=name,
                        histogram=np.histogram(sample,bins=np.linspace(0,1+1e-7,51))[0],**distribution(sample)))
                for source in (target,m):
                    s,_,r = ranks[source]
                    out['group_rank'].append(dict(target=target,fwl=mode,source=source,
                        role='SELF' if source==target else 'EXOGENOUS',rank=int(r.sum()),
                        condition=s[-1]/s[0] if r.all() else np.inf))
            for source,(s,_,r) in zip(sources,within):
                out['group_rank'].append(dict(target=target,fwl=mode,source=source,
                    role='ACTIVE-CROSS' if mask[target,source] else 'INACTIVE-CROSS',
                    rank=int(r.sum()),condition=s[-1]/s[0] if r.all() else np.inf))
            n, valid = normalized(c,tol)
            v = n[np.ix_(valid,valid)]
            values = abs(v[np.triu_indices(len(v),1)])
            scalar.append(dict(target=target,fwl=mode, **distribution(values),
                               histogram=np.histogram(values,bins=np.linspace(0,1+1e-7,51))[0],
                               excluded=','.join(map(str,ci[~valid]))))
            for dest, rows in [('blocks',blocks), ('restricted',restricted), ('pressure',pressure_rows)]:
                for row in rows:
                    row.pop('sources')
                out[dest].extend(rows)
    return out, gn, estimated_mask
