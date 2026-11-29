from itertools import product
import heapq
import numpy as np
from scipy.ndimage import label
from skimage.morphology import skeletonize


OFFSETS = tuple(v for v in product((-1,0,1),repeat=3) if any(v))


def supported_outlets(start,support,likelihood,targets,matrix,settings):
    start = tuple(start)
    if not support[start]:
        return {}
    parent = {start:None}
    best = {start:0.}
    queue = [(0.,0.,start)]
    contacts = {}
    steps = [(v,np.linalg.norm(matrix[:3,:3]@v)) for v in OFFSETS]
    expanded = 0
    while queue and expanded<settings['max_path_nodes']:
        cost,length,point = heapq.heappop(queue)
        if best[point]!=cost:
            continue
        expanded += 1
        for name,prob in targets.items():
            previous = parent[point]
            if prob[point]>=settings['object_cut'] and (previous is None or prob[previous]<settings['object_cut']):
                contacts.setdefault(name,[]).append(point)
        for direction,step in steps:
            if length+step>settings['path_search_mm']:
                continue
            nxt = tuple(p+d for p,d in zip(point,direction))
            if any(n<0 or n>=dim for n,dim in zip(nxt,support.shape)) or not support[nxt]:
                continue
            new = cost+step*-np.log(np.clip(likelihood[nxt],1e-6,.999999))
            if new<best.get(nxt,np.inf):
                parent[nxt],best[nxt] = point,new
                heapq.heappush(queue,(new,length+step,nxt))
    result = {}
    for name,sites in contacts.items():
        coordinates = np.asarray(sites)
        low = coordinates.min(0)
        box = np.zeros(coordinates.max(0)-low+1,dtype=bool)
        box[tuple((coordinates-low).T)] = True
        components,count = label(box,structure=np.ones((3,3,3)))
        region = components[tuple((coordinates-low).T)]
        for component in range(1,count+1):
            points = coordinates[region==component]
            current = min(map(tuple,points),key=best.__getitem__)
            chain = []
            while current is not None:
                chain.append(current)
                current = parent[current]
            result[name,component] = np.array(chain[::-1],dtype=int),points
    return result


def trace_paths(mask, center, terminal, junction, affine, settings):
    points = set(map(tuple,np.argwhere(skeletonize(mask))))
    links = {}
    lengths = {offset:float(np.linalg.norm(affine[:3,:3] @ offset)) for offset in OFFSETS}
    for point in sorted(points):
        adjacent = []
        for offset in OFFSETS:
            other = tuple(p+d for p,d in zip(point,offset))
            if other in points:
                adjacent.append((lengths[offset]*-np.log(max(float(center[other]),1e-8)),other))
        links[point] = [other for _,other in sorted(adjacent)]
    stops = {p for p,n in links.items() if len(n)!=2 or terminal[p]>=settings['endpoint_cut']
             or junction[p]>=settings['junction_cut']}
    visited = set()
    segments = []
    for start in sorted(stops)+sorted(points-stops):
        for neighbor in links[start]:
            edge = tuple(sorted((start,neighbor)))
            if edge in visited:
                continue
            visited.add(edge)
            path = [start,neighbor]
            while path[-1] not in stops and path[-1]!=start:
                nxt = next(item for item in links[path[-1]] if item!=path[-2])
                edge = tuple(sorted((path[-1],nxt)))
                if edge in visited:
                    break
                visited.add(edge)
                path.append(nxt)
            indices = np.asarray(path,dtype=int)
            delta = np.diff(indices,axis=0) @ affine[:3,:3].T
            arc = np.linalg.norm(delta,axis=1)
            if arc.sum()>=settings['min_arc_mm']:
                cost = float(arc @ -np.log(np.maximum(center[tuple(indices[1:].T)],1e-8)))
                segments.append((cost/arc.sum(),indices))
    return [indices for _,indices in sorted(segments,key=lambda item:item[0])[:settings['max_segments']]]
