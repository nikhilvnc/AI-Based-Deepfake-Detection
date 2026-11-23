"""Small regularized logistic model with group-disjoint cross fitting."""
import numpy as np

FEATURE_SETS = {
    'confidence_quality': ['confidence','face_size','sharpness','dark_fraction','bright_fraction'],
    'prediction_disagreement': ['confidence','face_size','sharpness','dark_fraction','bright_fraction','prediction_std'],
    'evidence_stability': ['confidence','face_size','sharpness','dark_fraction','bright_fraction','prediction_std',
                           'map_alignment','map_missing','concentration'],
}


def fit(x, y, steps=800):
    x, y = np.asarray(x,float), np.asarray(y,float)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Training data must be nonempty and finite')
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1
    z = np.column_stack([np.ones(len(x)),(x-mean)/scale])
    weights = np.zeros(z.shape[1])
    for _ in range(steps):
        prediction = 1/(1+np.exp(-np.clip(z @ weights,-30,30)))
        penalty = .02*weights; penalty[0] = 0
        weights -= .1*(z.T @ (prediction-y)/len(y)+penalty)
    return {'mean':mean.tolist(),'scale':scale.tolist(),'weights':weights.tolist()}


def predict(model,x):
    x = np.asarray(x,float)
    z = np.column_stack([np.ones(len(x)), (x-np.asarray(model['mean']))/np.asarray(model['scale'])])
    return 1/(1+np.exp(-np.clip(z @ np.asarray(model['weights']),-30,30)))


def cross_fit(x,y,groups,folds=5,seed=42):
    x,y,groups = np.asarray(x),np.asarray(y),np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError('Need at least three independent development source groups')
    np.random.default_rng(seed).shuffle(unique)
    assignments = {group:i % min(folds,len(unique)) for i,group in enumerate(unique)}
    fold = np.array([assignments[g] for g in groups])
    result = np.empty(len(y))
    for index in np.unique(fold):
        holdout = fold == index
        result[holdout] = predict(fit(x[~holdout],y[~holdout]),x[holdout])
    return result, fit(x,y)
