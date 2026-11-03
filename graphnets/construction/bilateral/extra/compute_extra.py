#!/usr/bin/env python3
"""Compute the main-paper values that no earlier JSON stored, directly from the graphs.

  1. mean triangles per node        -- 8k quotient vs Budapest  (tab:eightk-quotient-vs-budapest)
  2. effective diameter             -- 8k quotient vs Budapest  (same table)
  3. Budapest block shares          -- tab:block-pairs, plus the 175 edges and 79.9% sentence
  4. distinct distance profiles     -- pure power S^(x)3 vs deposited 8k parent (Remark, Sec. 4)

Writes extra_values.json next to this script and refuses to overwrite it. Read-only on every input.
Needs graphs/cnew_coarse.npz and graphs/cnew_parent.npz, which construct.py builds.
"""
import json, hashlib, os, sys
import numpy as np, networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

BIL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # graphnets/construction/bilateral
sys.path.insert(0, BIL)
import construct, static_tests, stats  # noqa: E402

QUOT = f'{BIL}/graphs/cnew_coarse.npz'
PARENT = f'{BIL}/graphs/cnew_parent.npz'
BUD = f'{BIL}/reference/budapest_1015_70654.edgelist'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extra_values.json')
if os.path.exists(OUT):
    sys.exit(f'{OUT} exists; refusing to overwrite')
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
out = {'inputs': {p: md5(p) for p in (QUOT, PARENT, BUD)},
       'script': os.path.abspath(__file__), 'networkx': nx.__version__}

Q = nx.Graph(); Q.add_edges_from(map(tuple, np.load(QUOT)['edges'].tolist()))
B = nx.read_edgelist(BUD, nodetype=int)
assert (Q.number_of_nodes(), Q.number_of_edges()) == (1015, 64760)
assert (B.number_of_nodes(), B.number_of_edges()) == (1015, 70654)

# 1 + 2: triangles and effective diameter (static_tests.measure is the paper's own scorer)
for name, G in (('quotient_8k', Q), ('budapest', B)):
    m = static_tests.measure(G)
    out[name] = {'n': G.number_of_nodes(), 'm': G.number_of_edges(),
                 'mean_triangles_per_node': float(np.mean(list(nx.triangles(G).values()))),
                 'effective_diameter': float(m['eff_diam'])}

# 3: Budapest block shares under its own 4-community Louvain partition (307/306/201/201)
part = None
for s in range(200):
    P = nx.community.louvain_communities(B, seed=s)
    if sorted(map(len, P), reverse=True) == [307, 306, 201, 201]:
        part, pseed = sorted(P, key=len, reverse=True), s; break
assert part is not None, 'no Louvain seed gave 307/306/201/201'
lab = {v: i for i, c in enumerate(part) for v in c}
W = np.zeros((4, 4), int)
for u, v in B.edges(): a, b = lab[u], lab[v]; W[a, b] += 1; W[b, a] += (a != b)
# majors = 0,1; each minor joins the hemisphere of the major it shares more edges with
hemi = {0: 0, 1: 1, 2: int(W[2, 1] > W[2, 0]), 3: int(W[3, 1] > W[3, 0])}
assert hemi[2] != hemi[3], 'minors did not split one per hemisphere'
within = sum(W[i, i] for i in range(4))
maj_min_same = sum(W[i, j] for i in (0, 1) for j in (2, 3) if hemi[i] == hemi[j])
maj_maj = W[0, 1]
minor_opp = sum(W[i, j] for i in range(4) for j in range(4) if i < j and hemi[i] != hemi[j]) - maj_maj
tot = B.number_of_edges()
assert within + maj_min_same + maj_maj + minor_opp == tot
inter = maj_maj + minor_opp
out['budapest_block_shares'] = {
    'louvain_seed': pseed, 'sizes': [len(c) for c in part], 'Q': nx.community.modularity(B, part),
    'within_lobe_pct': 100 * within / tot, 'major_minor_same_hemisphere_pct': 100 * maj_min_same / tot,
    'major_major_across_pct': 100 * maj_maj / tot, 'minor_to_opposite_hemisphere_pct': 100 * minor_opp / tot,
    'minor_to_opposite_hemisphere_edges': int(minor_opp),
    'interhemispheric_edges': int(inter), 'major_major_share_of_interhemispheric_pct': 100 * maj_maj / inter,
    'block_edge_matrix': W.tolist()}

# 4: distinct distance profiles
def profiles(n, edges):
    e = np.asarray(edges); A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = A + A.T
    D = shortest_path(A, unweighted=True, directed=False).astype(np.int16)
    diam = int(D.max())
    H = np.stack([np.bincount(row, minlength=diam + 1) for row in D])
    return len({r.tobytes() for r in H}), diam

seed = construct.build_seed(); E = np.array(seed)
pure = E.copy(); n = 20
for _ in range(2):                    # S (x) S (x) S, both orientations of every factor edge
    a = np.vstack([pure, pure[:, ::-1]]); s = np.vstack([E, E[:, ::-1]])
    u = (a[:, None, 0] * 20 + s[None, :, 0]).ravel(); v = (a[:, None, 1] * 20 + s[None, :, 1]).ravel()
    m = u < v; pure = np.stack([u[m], v[m]], 1); n *= 20
assert n == 8000 and len(pure) == 2 ** 2 * 31 ** 3
_, Ep, _, _ = stats.load_masks(PARENT)
assert len(Ep) == 477584
pp, pd = profiles(8000, pure); dp, dd = profiles(8000, Ep)
out['distance_profiles'] = {'pure_power_edges': int(len(pure)), 'pure_power_distinct_profiles': pp,
                            'pure_power_diameter': pd, 'orbit_bound': 1540,
                            'parent_edges': int(len(Ep)), 'parent_distinct_profiles': dp, 'parent_diameter': dd}

json.dump(out, open(OUT, 'x'), indent=1)
print(json.dumps(out, indent=1))
