from itertools import product
import math
import numpy as np
from scipy.ndimage import label
from ..q_route1.events import CLASSES


TILE = 16
MAX_TILES = 4096
MAX_QUERY_VOXELS = 262144
# 每块含十六进制位图、键及字典开销，另计当前查询的掩膜及连通域。
ATLAS_BYTES = MAX_TILES*(TILE**3//4+256)+MAX_QUERY_VOXELS*12


def tile_indices(low,high):
    return product(*(range(int(a)//TILE,(int(b)-1)//TILE+1) for a,b in zip(low,high)))


def key(name,index):
    return name+'/'+'/'.join(map(str,index))


def attach_receivers(edges,probability,affine,settings):
    tiles = {}
    shape = np.array(probability.shape[-3:])
    inv = np.linalg.inv(affine[:3,:3])
    extent = np.ceil(np.linalg.norm(inv,axis=1)*settings['field_path_mm']*2).astype(int)
    eligible = (e for e in edges if e['structure']=='PV' and e['id']==e['canonical_id'] and e['score']>=settings['edge_cut'])
    for e in sorted(eligible,key=lambda item:(-item['score'],item['id'])):
        name = e.get('candidate_label',e['target'])
        if name=='unknown':
            e['receiver_ref'] = dict(status='image_contact',points_mm=e['contact_mm'])
            continue
        ijk = np.rint(inv@(e['opening_mm']-affine[:3,3])).astype(int)
        low,high = np.maximum(0,ijk-extent),np.minimum(shape,ijk+extent+1)
        if (ijk<0).any() or (ijk>=shape).any():
            raise ValueError('受纳开口越出患者影像')
        ref = dict(structure=name,seed=ijk.tolist(),low=low.tolist(),high=high.tolist())
        e['receiver_ref'] = ref
        if math.prod(map(int,high-low))>MAX_QUERY_VOXELS:
            ref['status'] = 'query_volume_limit'
            continue
        indices = list(tile_indices(low,high))
        needed = [i for i in indices if key(name,i) not in tiles]
        if len(tiles)+len(needed)>MAX_TILES:
            ref['status'] = 'case_atlas_limit'
            continue
        for i in needed:
            start = np.array(i)*TILE
            stop = np.minimum(shape,start+TILE)
            region = tuple(slice(a,b) for a,b in zip(start,stop))
            mask = np.zeros((TILE,)*3,dtype=bool)
            block = probability[(0,CLASSES.index(name),*region)].numpy()
            mask[tuple(slice(0,n) for n in block.shape)] = block>=settings['object_cut']
            tiles[key(name,i)] = np.packbits(mask,axis=None).tobytes().hex()
        ref['status'] = 'stored'
    return dict(affine=affine.tolist(),tile_size=TILE,blocks=tiles,cap_tiles=MAX_TILES)


def receiver_contains(atlas,ref,points_mm,tolerance):
    if ref['status']=='image_contact':
        contact = np.asarray(ref['points_mm'])
        return [dict(contains=True,reason=None) if np.min(np.linalg.norm(contact-point,axis=1))<=tolerance else
            dict(contains=None,reason='outside_observed_contact') for point in points_mm]
    if ref['status']!='stored':
        return [dict(contains=None,reason=ref['status']) for _ in points_mm]
    low,high = np.asarray(ref['low']),np.asarray(ref['high'])
    if math.prod(map(int,high-low))>MAX_QUERY_VOXELS or atlas['tile_size']!=TILE:
        raise ValueError('受纳区域版本或体素预算不符')
    region = np.zeros(tuple(high-low),bool)
    for i in tile_indices(low,high):
        origin = np.array(i)*TILE
        packed = bytes.fromhex(atlas['blocks'][key(ref['structure'],i)])
        box = np.unpackbits(np.frombuffer(packed,np.uint8)).reshape((TILE,)*3)
        a,b = np.maximum(low,origin),np.minimum(high,origin+TILE)
        region[tuple(slice(x,y) for x,y in zip(a-low,b-low))] = box[tuple(slice(x,y) for x,y in zip(a-origin,b-origin))]
    components,_ = label(region,structure=np.ones((3,3,3)))
    component = components[tuple(np.asarray(ref['seed'])-low)]
    border_labels = set()
    for axis in range(3):
        for side in (0,-1):
            border_labels.update(np.unique(components.take(side,axis=axis)))
    affine = np.asarray(atlas['affine'])
    inv = np.linalg.inv(affine[:3,:3])
    reach = tolerance*np.linalg.norm(inv,axis=1)
    found = []
    for point in points_mm:
        voxel = inv@(point-affine[:3,3])
        lo = np.ceil(voxel-reach).astype(int)
        hi = np.floor(voxel+reach).astype(int)+1
        a,b = np.maximum(low,lo),np.minimum(high,hi)
        if (b<=a).any() or not component:
            found.append(dict(contains=None,reason='independent_point_outside_stored_region' if (b<=a).any() else 'unsupported_seed'))
            continue
        local = tuple(slice(x,y) for x,y in zip(a-low,b-low))
        locations = np.argwhere(components[local]==component)+a
        if (np.linalg.norm((locations-voxel)@affine[:3,:3].T,axis=1)<=tolerance).any():
            found.append(dict(contains=True,reason=None))
        elif (lo<low).any() or (hi>high).any():
            found.append(dict(contains=None,reason='independent_neighborhood_partially_stored'))
        elif component in border_labels and (set(np.unique(components[local]))-{0}) & border_labels:
            found.append(dict(contains=None,reason='connectivity_beyond_stored_region_unknown'))
        else:
            found.append(dict(contains=False,reason='no_supported_component_at_reviewed_point'))
    return found
