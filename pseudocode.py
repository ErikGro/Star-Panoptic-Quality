from collections import defaultdict
from dataclasses import dataclass
from functools import reduce
from typing import Sequence, Set
import numpy as np
import numpy.typing as npt

Segment = npt.NDArray[np.bool] # binary mask

@dataclass
class Edge():
    leaf: Segment
    center: Segment
    weight: float


def intersection_over_first(a: Segment, b: Segment) -> float:
    if np.count_nonzero(a) == 0:
        return 0
    
    return np.count_nonzero(a & b) / np.count_nonzero(a)

def IoU(a: Segment, b: Segment) -> float:
    union_count = np.count_nonzero(a | b)

    # convention: IoU(x, ∅) := 0
    if union_count == 0:
        return 0.0
        
    return np.count_nonzero(a & b) / union_count

def U(segments: Sequence[Segment]) -> Segment:
    return reduce(lambda acc, curr: acc | curr, segments)

# 1. Compute directed & weighted center-candidates graph C (leaf -> center)
# First prop are leaf candidates (in/tail)
# Second prop are center candidates (out/head)
# Third prop is the weight of the edge
leaf_center_candidate_edges: list[Edge] = []

# Helper dict for lookup of incident edges of segments
segment_edges: dict[Segment, Set[Edge]] = defaultdict()


def add_edge(edge: Edge):
    leaf_center_candidate_edges.append(edge)
    segment_edges[edge.leaf].add(edge)
    segment_edges[edge.center].add(edge)

def remove_edge(edge: Edge):
    leaf_center_candidate_edges.remove(edge)
    segment_edges[edge.leaf].remove(edge)
    segment_edges[edge.center].remove(edge)

def degree_in(segment: Segment) -> int:
    return sum(1 for edge in segment_edges[segment] if edge.center == segment)

def degree_out(segment: Segment) -> int:
    return sum(1 for edge in segment_edges[segment] if edge.leaf == segment)

def center(segment: Segment) -> Segment:
    return next(filter(lambda edge: edge.center == segment, segment_edges[segment])).center


def main():
    G: Set[Segment] = set() # Ground truth segments
    P: Set[Segment] = set() # Prediction segments

    bidirectional_edges: set[tuple[Segment, Segment]] = set()

    # non-overlap property -> there cannot be edges between edges within the same set 
    for g in G:
        for p in P: # O(n^2)
            IoG = intersection_over_first(g, p)
            if (IoG > 0.5):
                add_edge(Edge(g, p, IoP))

            IoP = intersection_over_first(p, g)
            if (IoP > 0.5):
                add_edge(Edge(p, g, IoG))

            if (IoP > 0.5 and IoG > 0.5):
                bidirectional_edges.add((g, p))


    # 2. Disambiguate bidirectional edges by definig center
    # Each segment can be either a center or a leaf - never both (Double counting segments forbidden)
    # Does this turn the graph into a forest?
    for a, b in bidirectional_edges:
        if degree_in(a) > 1 and degree_in(b) == 1:
            remove_center = b # a is center of multiple nodes and b has only a as leaf -> Remove edges pointing at b
        elif degree_in(b) > 1 and degree_in(a) == 1:
            remove_center = a # b is center of multiple nodes and a has only b as leaf -> Remove edges pointing at a
        elif degree_in(a) == 1 and degree_in(b) == 1:
            remove_center = a # Clean match - for now, we remove simply the first one
        else:
            # Complicated case - both center candidates have multiple incoming edges
            # May a locally worse center be globally better?
            # This decides whether this edge contributes to a merge or a split component
            # delete the arrow out of whichever of a, b yields the larger IoU(c, ℓ) - is this sensible?
            remove_center = a if intersection_over_first(a, b) > intersection_over_first(b, a) else b

        remove_edge(next(filter(lambda e: e.center == remove_center, leaf_center_candidate_edges)))

    # 3. Remove paths
    # All segments which belong to a path are conflicting with the PCQ invariant
    conflicted_segments = [segment for segment in G.union(P) if degree_in(segment) >=1 and degree_out(segment) == 1]
    for seg in sorted(conflicted_segments, key=lambda x: np.count_nonzero(x)): # reverse?
        if degree_in(seg) == 0 or degree_out(seg) == 0:
            continue # solved by an earlier step
        seg_center = center(seg)
        seg_leaf_candidates = [e.leaf for e in segment_edges[seg] if e.center == seg]
        seg_center_leaf_candidates = [e.leaf for e in segment_edges[seg_center] if e.center == seg_center and e.center != seg]
        leaf_IoU = IoU(seg_center, U(seg_center_leaf_candidates) | seg)
        center_IoU =  IoU(seg_center, U(seg_center_leaf_candidates)) + IoU(seg, U(seg_leaf_candidates))

        if center_IoU > leaf_IoU:
            remove_edge(next(filter(lambda e: e.leaf == seg, seg_center)))
        else:
            for edge in [e for e in leaf_center_candidate_edges if e.center == seg]:
                remove_edge(edge)
