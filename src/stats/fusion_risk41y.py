"""Network-grouped conditional risk models and observable-only inference."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

GROUPS={
    'structural':('selection_frequency','rank_memory','relative_magnitude','support_entry'),
    'score':('posterior_score','local_score','pooled_score','disagreement','score_agreement','row_cosine'),
    'uncertainty':('posterior_variance','observation_variance','paired_covariance','disagreement_snr','effective_transitions'),
    'information':('curvature','condition','nuisance_leakage','observability'),
    'temporal':('persistence','compatibility','change','input_persistence'),
    'acceptance':('reference_delta','stability_margin'),
    'spectral':('spectral_low','spectral_mid','spectral_high'),
}
FEATURES=tuple(key for group in GROUPS.values() for key in group)
FULL=tuple(key for key in FEATURES if key not in GROUPS['spectral'])
ABLATIONS={**{name:cols for name,cols in GROUPS.items() if name in ('structural','score','uncertainty','temporal')},
           'structural_score':GROUPS['structural']+GROUPS['score'],'score_temporal':GROUPS['score']+GROUPS['temporal'],
           'full':FULL,'full_spectral':FEATURES}


def _design(X,kind):
    value=np.clip(X,-5.,5.)
    if kind=='piecewise':
        value=np.column_stack((value,np.maximum(value,0.),np.maximum(value-1.,0.)))
    return np.column_stack((np.ones(len(value)),value))


def fit(features,moment,energy,network,columns,ridge,kind):
    X=np.array([[row[field] for field in columns] for row in features],dtype=float)
    if not all(np.isfinite(value).all() for value in (X,moment,energy)):
        raise ValueError('Risk calibration requires finite features and targets')
    ids,counts=np.unique(network,return_counts=True)
    sizes=dict(zip(ids,counts))
    weights=np.array([1./sizes[key] for key in network]); weights/=weights.mean()
    center=np.average(X,axis=0,weights=weights)
    scale=np.sqrt(np.average((X-center)**2,axis=0,weights=weights)).clip(min=1e-8)
    Z=_design((X-center)/scale,kind)
    ridge_matrix=ridge*np.eye(Z.shape[1]); ridge_matrix[0,0]=0.
    target=np.column_stack((moment,energy))
    coef=np.linalg.solve((Z.T*weights)@Z+ridge_matrix,(Z.T*weights)@target)
    model=dict(version=1,columns=list(columns),center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),
               energy_floor=max(1e-12,1e-4*np.mean(energy)),kind=kind,ridge=ridge,training_networks=[int(i) for i in ids],
               bounds=[0.,1.],acceptance='41X_BOUND_AND_STABILITY',fallback='POSTERIOR_ONLY')
    if kind=='logistic':
        beneficial=moment<0.
        if beneficial.any() and not beneficial.all():
            def objective(coef):
                prediction=Z@coef
                loss=np.dot(weights,np.logaddexp(0.,prediction)-beneficial*prediction)+.5*coef@ridge_matrix@coef
                gradient=Z.T@(weights*(expit(prediction)-beneficial))+ridge_matrix@coef
                return loss,gradient
            trained=minimize(objective,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1000})
            if not trained.success:
                raise ArithmeticError('Logistic risk gate did not converge')
            model['classifier']=trained.x.tolist()
    return model


def predict(model,rows,guard=False):
    """A frozen policy takes only named observable feature dictionaries."""
    X=np.asarray([[row[key] for key in model['columns']] for row in rows],dtype=float)
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite observable inference input')
    X=(X-model['center'])/model['scale']
    Z=_design(X,model['kind'])
    m,energy=(Z@np.asarray(model['coef'])).T
    energy=np.maximum(energy,model['energy_floor'])
    weight=np.clip(-m/energy,*model['bounds'])
    if 'classifier' in model:
        # Probability gates the continuous estimated magnitude of benefit.
        weight*=np.clip(2*expit(Z@np.asarray(model['classifier']))-1.,0.,1.)
    outside=np.max(abs(X),axis=1)>5.
    if guard:
        reliability=np.array([row['compatibility'] for row in rows])
        weight*=np.where(outside,0.,np.clip(reliability,0.,1.))
    return dict(weights=weight,moment=m,energy=energy,out_of_domain=outside,
                predicted_reduction=-(2*weight*m+weight**2*energy))


def train(rows,moment,energy,network,columns,kind,ridges=(1.,10.)):
    network=np.asarray(network)
    ids=np.unique(network)
    if len(ids)<3:
        raise ValueError('At least three independent training networks are required')
    cv=[]
    for ridge in ridges:
        for held in ids:
            keep=network!=held
            model=fit([row for row,use in zip(rows,keep) if use],moment[keep],energy[keep],network[keep],columns,ridge,kind)
            pred=predict(model,[row for row,use in zip(rows,keep) if not use])
            weights=pred['weights']
            delta=2*moment[~keep]*weights+energy[~keep]*weights**2
            cv.append(dict(ridge=ridge,held_network=int(held),excess_risk=float(np.mean(delta))))
    best=min(ridges,key=lambda ridge:(np.mean([x['excess_risk'] for x in cv if x['ridge']==ridge]),ridge))
    return fit(rows,moment,energy,network,columns,best,kind),cv
