"""Deterministic calibration, selective risk and source-cluster uncertainty."""
import numpy as np
from scripts.evaluate import metrics


def detection_metrics(labels, scores, threshold=.5):
    y, p = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    result = metrics([{'label':'fake' if a else 'real', 'score':float(b)} for a,b in zip(y,p)], threshold)
    result['threshold_status'] = 'selected on calibration split'
    result['brier'] = float(np.mean((p-y)**2)) if len(y) else None
    bins = np.minimum((p*10).astype(int),9)
    result['ece'] = sum(float(abs(y[mask].mean()-p[mask].mean()))*mask.mean()
                        for index in range(10) if (mask := bins == index).any()) if len(y) else None
    # Average precision, grouping tied scores together.
    ap = 0.; previous_recall = 0.
    for cutoff in sorted(set(p), reverse=True):
        accepted = p >= cutoff
        recall = float(y[accepted].sum()/y.sum()) if y.sum() else 0.
        ap += (recall-previous_recall)*float(y[accepted].mean())
        previous_recall = recall
    result['average_precision'] = ap if y.sum() else None
    return result


def risk_coverage(errors, reliability):
    errors, reliability = np.asarray(errors, float), np.asarray(reliability, float)
    # Expected risk under random selection within boundary ties: no row-order advantage.
    points = []
    for fraction in (.1,.25,.5,.75,1.):
        count = max(1, int(np.ceil(len(errors)*fraction)))
        cutoff = np.sort(reliability)[-count]
        above, tied = reliability > cutoff, reliability == cutoff
        risk = (errors[above].sum() + (count-above.sum())*errors[tied].mean())/count
        points.append({'coverage':count/len(errors), 'accepted':count, 'risk':float(risk)})
    return points


def cluster_interval(values, groups, seed=42, draws=500):
    values, groups = np.asarray(values, float), np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 2:
        return None
    rng = np.random.default_rng(seed)
    clusters = [values[groups == group] for group in unique]
    means = [np.concatenate([clusters[i] for i in rng.integers(0,len(unique),len(unique))]).mean() for _ in range(draws)]
    return [float(v) for v in np.quantile(means,[.025,.975])]


def select_threshold(y, p):
    # Fixed objective: maximum F1; ties prefer the threshold closest to 0.5.
    candidates = sorted(set([.5, *map(float,p)]), key=lambda t:abs(t-.5))
    y,p=np.asarray(y,dtype=bool),np.asarray(p,dtype=float)
    def f1(t):
        predicted=p>=t
        tp=int((predicted & y).sum())
        denominator=int(predicted.sum()+y.sum())
        return 2*tp/denominator if denominator else 0.
    # Threshold selection needs only F1, not a full PR/AUC calculation per candidate.
    return max(candidates,key=f1)


def acceptance_threshold(errors, reliability, maximum_risk=.1, minimum_samples=20):
    """Development-only operating point; Wilson bound is not a domain-shift guarantee."""
    errors, reliability = np.asarray(errors), np.asarray(reliability)
    choices = []
    for threshold in sorted(set(reliability)):
        accepted = reliability >= threshold
        n = int(accepted.sum())
        if n < minimum_samples:
            continue
        rate = float(errors[accepted].mean()); z = 1.96
        upper = (rate+z*z/(2*n)+z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n)))/(1+z*z/n)
        if upper <= maximum_risk:
            choices.append((n,float(threshold)))
    return max(choices)[1] if choices else None
