import numpy as np
from scipy.ndimage import maximum_filter
from ..q_route1.candidates import _candidate,_iou
from ..q_route1.events import CLASSES


def extend_candidates(image,coarse,candidates,settings):
    fixed = [c for c in candidates if c.source=='fixed']
    learned = [c for c in candidates if c.source!='fixed']
    if settings['candidate_policy']=='original' or not fixed:
        return candidates
    stride = settings['candidate_stride']
    grid = tuple(slice(None,None,stride) for _ in range(3))
    ct = image[(0,*grid)]
    probability = coarse[(0,slice(None),*grid)].numpy()
    vessel = probability[CLASSES.index('PV')]
    vein = probability[[CLASSES.index(k) for k in ('SVC','IVC','RA','LA')]].max(0)
    blood = ct[(vessel>=settings['base_cut'])|(vein>=settings['object_cut'])]
    if not blood.size:
        return candidates
    low,high = np.quantile(blood,[.1,.9])
    enhanced = (ct>=low)&(ct<=high)
    near_pv = maximum_filter(vessel,size=5)
    near_vein = maximum_filter(vein,size=5)
    score = enhanced*near_pv*near_vein*(1-vessel)
    peaks = np.argwhere((score>settings['expansion_cut'])&(score==maximum_filter(score,size=3)))
    ordered = sorted(peaks,key=lambda p:-float(score[tuple(p)]))
    selected = []
    for p in ordered:
        candidate = _candidate(p*stride,'venous_extension',2,score[tuple(p)])
        if all(_iou(candidate,c,image.shape[1:])<.8 for c in selected+learned):
            selected.append(candidate)
            if len(selected)==len(fixed):
                break
    for candidate in fixed:
        if len(selected)==len(fixed):
            break
        if all(_iou(candidate,c,image.shape[1:])<.8 for c in selected+learned):
            selected.append(candidate)
    return selected+learned
