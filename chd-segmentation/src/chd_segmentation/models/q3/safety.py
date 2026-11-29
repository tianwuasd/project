import numpy as np


def connection_safety(reference,evidence,edges,refs,assignment,negative,tolerance):
    omitted = {r['roi'] for r in evidence.get('omitted_roi_evidence',[])}
    low,high = evidence['core_interval']
    transforms = [np.linalg.inv(r['affine']) for r in evidence['rois'] if r['id'] not in omitted]
    def retained(path):
        if path is None or len(path)<2:
            return False
        # 每段在仿射核心中的参数区间取并集，跨块间隙不能计作完整走廊。
        for a,b in zip(np.asarray(path)[:-1],np.asarray(path)[1:]):
            intervals = []
            for inv in transforms:
                start = inv[:3,:3]@a+inv[:3,3]
                delta = inv[:3,:3]@(b-a)
                flat = abs(delta)<1e-12
                if np.any(flat & ((start<low)|(start>high-1))):
                    continue
                bounds = np.sort(np.vstack([(low-start[~flat])/delta[~flat],(high-1-start[~flat])/delta[~flat]]),axis=0)
                intervals.append((bounds[0].max(initial=0.),bounds[1].min(initial=1.)))
            covered = 0.
            for left,right in sorted(intervals):
                if left>covered:
                    break
                covered = max(covered,right)
            if covered<1.:
                return False
        return True
    matches = {r['reference_index']:r['edge_id'] for r in assignment['matches']}
    candidates = {e['id']:e for e in edges}
    reviewed = set(matches.values())
    unknown = sorted(set(candidates)-reviewed)
    ambiguous = set(negative['ambiguous_reference_indices'])
    uncertain = {}
    readable = []
    for j in negative['evaluable_reference_indices']:
        ref = refs[j]
        possible = []
        for key in unknown:
            candidate = candidates[key]
            if candidate['structure']!=ref['structure'] or (candidate.get('identity_verified') and candidate['target']!=ref['target']):
                continue
            if (np.linalg.norm(np.subtract(candidate['opening_mm'],ref['opening_mm']))<=tolerance and
                    np.linalg.norm(np.subtract(candidate['path_mm'][0],ref['corridor_start_mm']))<=tolerance):
                possible.append(key)
        if possible:
            uncertain[j] = possible
            continue
        coords = ref.get('corridor_path_mm',ref.get('source_path_mm'))
        if j in matches:
            coords = candidates[matches[j]]['path_mm']
        if j not in ambiguous and retained(coords) and retained([ref['opening_mm'],ref['opening_mm']]) and retained(
                [ref['corridor_start_mm'],ref['corridor_start_mm']]):
            readable.append(j)
    hits = set(negative['matched_reference_indices'])
    review = reference.get('negative_review',{})
    reasons = []
    for active,why in ((not review.get('reference_source') or review.get('whole_case_complete') is not True,'partial_independent_review'),
            (omitted,'omitted_roi'),(unknown,'unreviewed_candidates'),(assignment['ambiguities'],'ambiguous_associations'),
            (not negative['denominator'] or len(readable)!=negative['confirmed'],'incomplete_negative_review')):
        if active:
            reasons.append(why)
    return dict(value=None if reasons else len(hits),reasons=reasons,confirmed_lower_bound=len(hits),
        reviewed_denominator=negative['denominator'],retained_rate_numerator=len(hits.intersection(readable)),
        retained_reviewed_total=len(readable),retained_evidence_rate=len(hits.intersection(readable))/len(readable) if readable else None,
        unresolved_reference_indices=sorted(set(negative['evaluable_reference_indices'])-set(readable)),
        unresolved_candidate_regions=uncertain,unreviewed_candidate_ids=unknown,reviewed_negative_indices_in_retained_rois=readable)
