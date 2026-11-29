from copy import deepcopy
import numpy as np
from scipy.spatial import cKDTree


SAMPLES = ('points_mm','radius_mm','visible','visibility_score','center_score','ct','point_sources')


def alignment(first,second,settings,*,ordered=False,visible=True,require_extension=True):
    a,b = np.asarray(first['points_mm']),np.asarray(second['points_mm'])
    best = None
    for reverse in ((False,) if ordered else (False,True)):
        p = b[::-1] if reverse else b
        d,i = cKDTree(a).query(p)
        ta,tb = np.gradient(a,axis=0),np.gradient(p,axis=0)
        cosine = (ta[i]*tb).sum(1)/np.maximum(np.linalg.norm(ta[i],axis=1)*np.linalg.norm(tb,axis=1),1e-8)
        ct = np.asarray(second['ct'])[::-1] if reverse else np.asarray(second['ct'])
        physical = np.minimum(settings['merge_mm'],np.minimum(np.asarray(first['radius_mm'])[i],
            np.asarray(second['radius_mm'])[::-1] if reverse else np.asarray(second['radius_mm'])))
        ok = (d<=physical)&(cosine>=settings['merge_cos'])&(abs(np.asarray(first['ct'])[i]-ct)<=settings['ct_difference'])
        if visible:
            av = np.array([v is True for v in first['visible']])
            bv = np.array([v is True for v in second['visible']])
            ok &= av[i] & (bv[::-1] if reverse else bv)
        runs = np.split(np.flatnonzero(ok),np.flatnonzero(np.diff(np.flatnonzero(ok))!=1)+1)
        for run in runs:
            if len(run)<2 or (np.diff(i[run])<0).any():
                continue
            j,k = run[0],run[-1]
            m,n = i[j],i[k]
            length = np.linalg.norm(np.diff(p[j:k+1],axis=0),axis=1).sum()
            if length<settings['merge_arc_mm'] or m==n or (visible and not av[m:n+1].all()):
                continue
            # 共享弧段的同一端若双方都有未匹配延伸，保留为有分歧的独立分支。
            if require_extension and ((j>0 and m>0) or (k<len(p)-1 and n<len(a)-1)):
                continue
            fit = (float(length),reverse,int(j),int(k),int(m),int(n),i[j:k+1])
            if best is None or fit[0]>best[0]:
                best = fit
    return best


def merge_branch(rep,b,fit):
    _,reverse,j,k,m,n,nearest = fit
    samples = {key:list(reversed(b[key])) if reverse else list(b[key]) for key in SAMPLES}
    for idx,src in zip(nearest,samples['point_sources'][j:k+1]):
        rep['point_sources'][idx] = sorted(set(rep['point_sources'][idx]+src))
    for key in SAMPLES:
        rep[key] = samples[key][:j]+rep[key]+samples[key][k+1:]
    for side,extended in enumerate((j>0,k<len(samples['points_mm'])-1)):
        if extended:
            origin = 1-side if reverse else side
            for key in ('endpoint_score','junction_score','endpoint_source'):
                rep[key][side] = b[key][origin]
    rep['source_ids'].append(b['id'])


def stitch(branches,edges,settings):
    groups = {}
    for b in branches:
        b['source_ids'] = [b['id']]
        b['endpoint_source'] = [dict(branch_id=b['id'],side=i,roi=b['roi']) for i in range(2)]
        b['point_sources'] = [[b['id']] for _ in b['points_mm']]
        groups.setdefault(b['roi'],[]).append(b)
    canonical,aliases = [],{}
    for group in groups.values():
        proposals = {}
        for b in group:
            candidates = []
            b['uncertain_overlap_ids'] = []
            for rep in canonical:
                if rep['structure']==b['structure']:
                    fit = alignment(rep,b,settings)
                    if fit is not None:
                        candidates.append((rep,fit))
                    elif alignment(rep,b,settings,visible=False,require_extension=False) is not None:
                        b['uncertain_overlap_ids'].append(rep['id'])
            proposals[b['id']] = candidates
        for b in group:
            matches = proposals[b['id']]
            b['overlapping_ids'] = [rep['id'] for rep,_ in matches]
            if len(matches)==1 and not b['uncertain_overlap_ids'] and sum(
                    any(r['id']==matches[0][0]['id'] for r,_ in proposals[x['id']])
                    or matches[0][0]['id'] in x['uncertain_overlap_ids'] for x in group)==1:
                rep,fit = matches[0]
                merge_branch(rep,b,fit)
                aliases[b['id']] = rep['id']
            else:
                canonical.append(deepcopy(b))
                aliases[b['id']] = b['id']
    unique = []
    for roi in dict.fromkeys(e['roi'] for e in edges):
        current = [e for e in edges if e['roi']==roi]
        proposals = {}
        for e in current:
            e['branch_id'] = aliases[e['source']]
            e['score'] = float(1/(1+np.exp(-np.clip(e['logit'],-80,80))))
            def curve(edge):
                return dict(points_mm=edge['path_mm'],radius_mm=edge['path_radius_mm'],ct=edge['path_ct'],visible=edge['path_visible'])
            proposals[e['id']] = [r for r in unique if r['branch_id']==e['branch_id'] and r['target']==e['target']
                and r['visible'] is True and e['visible'] is True
                and np.linalg.norm(np.subtract(r['opening_mm'],e['opening_mm']))<=settings['merge_mm']
                and alignment(curve(r),curve(e),settings,ordered=True) is not None]
        for e in current:
            options = proposals[e['id']]
            if len(options)==1 and sum(any(x['id']==options[0]['id'] for x in v) for v in proposals.values())==1:
                e['canonical_id'] = options[0]['id']
            else:
                e['canonical_id'] = e['id']
                unique.append(e)
    return canonical,aliases
