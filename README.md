# tensormind

> **Authorship.** This repository is a joint project between **Vahid R. Ramezani**
> and **Claude**, Anthropic's AI model, working in Claude Code. The Claude versions
> recorded in the git history are **Claude Opus 5** (September 2026) and
> **Claude Opus 5.5** (October–November 2026, model ID `claude-opus-5-5`).

Code to build the graphs in *Chromatically Constrained Tensor Graphs: Concurrency
and Connectome Topology* and measure them.

Everything is grown from a hard-coded seed. The only input file in this
repository is the Budapest reference connectome, used for comparison.

## Supporting material

The article's own Supplementary Material is a separate, shorter file.
The full construction procedures, parameter accounting, null-model definitions,
extended audits and model specifications are in:

- **[`docs/repository_notes.tex`](docs/repository_notes.tex)** — *Repository
  notes for "Chromatically Constrained Tensor Graphs: Concurrency and Connectome
  Topology"*. Figures it uses are in `docs/figures/`. These repository notes are
  not the journal's Supplementary Material, which is shorter (proofs, the
  inpainting protocol, the local construction, the 8,000-node analyses). The
  notes also keep the exploratory relocation pipeline and the auxiliary
  16,807-node experiments, and every number they share with the article matches
  it.

To build the PDF:

```bash
cd docs && pdflatex repository_notes.tex && pdflatex repository_notes.tex
```

Needs `tcolorbox` (Debian/Ubuntu: `sudo apt install texlive-latex-extra`).

```
graphnets/                      build the graphs and measure them
  Budapest/                     budapest_connectome.gml   1,015 nodes / 70,654 edges
  construction/
    bilateral/                  THE 8,000-NODE SEED-ENCODED CONSTRUCTION
                                  -- one of the two the main article emphasises
      blockwise/                  the same parent, coarsened by Louvain alone
      bundles/                    fibre-bundle post-processing
    local/                      the local prune-repair construction
                                  -- the other one the main article emphasises
    global/                     the integrated parent, and the earlier
                                  quotient/lift path
    finalgraph/                 parent -> degree-matched quotient. The optional
                                  fibre-bundle refinement; the repository
                                  notes mark it exploratory
  graphmetrics/                 seven metric scripts
  ablation/                     does the chromatic constraint do anything?
  expressiveness/               grammar sweep over seeds, chi and closure

graphdynamics/                  the inpainting models
  v1003/                        Graph + supernode attention  <- the reported arm
  feeder1004/                   Graph, attention removed (the ablation arm)
  unet/                         U-Net baseline (takes no graph)
  v1004bundle/                  Graph with bundle-map message passing
```

**Which construction the article reports.** The main text emphasises the
`local/` prune-repair construction and the `bilateral/` 8,000-node seed-encoded
construction. The `finalgraph/` relocation pipeline is retained as an optional
refinement, for the case where fibre-bundle multiplicity is targeted explicitly;
the repository notes head those sections "Exploratory; not part of the main
article's reported results". This README described `finalgraph/` as "THE PAPER'S
GRAPH" and omitted `bilateral/`, `ablation/` and `expressiveness/` entirely until
2026-09-25, having been written before the article was reorganised.

The two halves are independent. `graphnets/` needs nothing but Python;
`graphdynamics/` ships its graph already built and needs CelebA-HQ and a GPU.
See `graphdynamics/README.md` for that side.

## Requirements

```bash
pip install numpy scipy networkx==3.5 matplotlib
pip install pandas scikit-learn   # NMI/ARI and Budapest comparison lines in bilateral/
pip install python-louvain        # finalgraph/step4_degree_match.py (imported as `community`)
pip install pynauty        # needed only for orbit entropy in run_complexity.py
pip install igraph leidenalg      # coarsening_sweep/louvain_family_sweep.py only (Leiden arms)
```

Install `python-louvain` under exactly that name. The script imports it as
`community`, but the PyPI package called `community` is unrelated and the import
still fails.

**Pin `networkx==3.5`.** Every coarsening step calls `louvain_communities`, which
gives slightly different partitions on different networkx versions even at fixed
seed 42. Other versions produce a near-identical but not bit-identical graph.

Reference environment: python 3.13.5, numpy 2.3.4, networkx 3.5, scipy 1.16.2.

---

# Part 1 — Build the graphs

## Step 1. The 8,000-node construction  (independent of everything else)

This is one of the two constructions the main article emphasises, and it
needs nothing from the other steps. Start here if that is what you want.

```bash
cd graphnets/construction/bilateral
python3 construct.py             # build and verify parent + quotient  (~30 s)
python3 export_graphs.py         # write graphs/ -- needed by everything downstream
```

Self-contained: it reads no file, and grows both graphs from the 20-vertex seed
in `construct.py`. `construct.py` verifies as it goes but writes nothing;
`export_graphs.py` writes the four files that `stats.py`, `bundles/bundles.py`,
`make_figures.py` and the inpainting models read. They are `.gitignored` because
they are regenerable, so a fresh checkout must run this first.

Outputs, in `bilateral/graphs/`:
- `cnew_parent.npz` — **8,000 / 477,584**, three tripartite masks
- `cnew_parent_supernode.npz` — the same plus the 1,015-supernode map. This is
  the substrate the recurrent models use; copy it to
  `graphdynamics/graph_8k_parent_supernode.npz`
- `cnew_coarse.npz` + `cnew_coarse_w.npy` — **1,015 / 64,760** and its bundle
  weights

See `bilateral/README.md`.

## Step 2. The global parent  (required first for steps 3 and 4)

```bash
cd graphnets/construction/global
bash build_mild_graph.sh
```

Three stages, ~seed 42 throughout, deterministic:

| stage | script | edges |
|---|---|---|
| 1 | `build_graph_conscious.py --steps 4 --inter-ratio 0.35 --add 20168` | 273,695 |
| 2 | `graph_bridge_paper.py --max-add 84000` | 357,695 |
| 3 | `graph_sparsify_memb.py --target-db 3.8 --batch 20000 --min-edges 100000 --min-degree 2` | **337,983** |

Output: `construction/global/graph_brain_mild.npz` — **16,807 nodes / 337,983 edges**.

The flags matter. The scripts' own defaults are different (`--inter-ratio`
defaults to 0.3, `--add` to 10000); running them bare gives a different graph.
`build_mild_graph.sh` has the right values, so use it.

See `construction/global/README.md` for the full stage-by-stage description.

## Step 3. The final graph pair  (the optional fibre-bundle refinement)

```bash
cd graphnets/construction/finalgraph
python3 step1_match_bundles.py        # relocation + Budapest bundle match
python3 step2_symmetric_swap_lift.py  # 6,500-edge swap + Feeder inversion
python3 step4_degree_match.py         # degree-sequence refinement
```

Outputs, in that directory:
- `parent_degmatch_masks.npz` — **16,807 / 337,980**, the final parent, carries
  the 1,015-supernode map
- `graph_degmatch.npz` + `degmatch_w.npy` — **1,015 / 71,098**, the final
  quotient and its bundle weights

The quotient is *derived* from the parent by counting cross-supernode edges,
never authored. Full description, endpoint rules, results and caveats in
`finalgraph/README.md`.

(There is no `step3`; the numbering is historical. A bridge-protected variant
occupied that slot and was dropped — see `finalgraph/README.md`.)

## Step 4. The earlier coarsening  (no longer how the quotient is obtained)

**The global parent is still required — it is the input to step 3 — but it is no
longer coarsened to Budapest this way.** These scripts applied a tiered selection
that displayed 70,538 of the 143,679 supernode pairs holding at least one parent
edge. That is what `finalgraph/` replaces: not showing a pair means deleting its
parent edges, and deleting all 101,816 of them disconnects the parent into three
components. `finalgraph/` relocates them instead.

One thing here is still needed. `save_v146_npz.py` produces the witness weights
and the displayed-pair list that `finalgraph/inputs/v146_weights.pkl` holds, and
step1 reads them as its starting point. The shipped `.pkl` means you do not have
to rerun it, but this is where it came from.

```bash
python3 graphnets/construction/global/quotient/save_v146_npz.py
python3 graphnets/construction/global/quotient/lift/invert146_feeder.py
```

`invert146_feeder.py` saves the lift in about a minute, then runs a 100-null
audit of the 16,807-node lift, which takes hours; stop it after the `Saved ...`
lines if you need only the graph.
- `quotient/graph_v14.npz` — 1,015 / 70,538 (pre-swap)
- `quotient/graph_v146_6500.npz` — 1,015 / 70,538 (post-swap)
- `quotient/lift/graph_brain_mild_v146_feeder.npz` — 16,807 / 344,483 (feeder lift)

The feeder lift was the substrate for the earlier inpainting runs. **The models
now train on the final parent** — shipped as
`graphdynamics/graph_degmatch_parent_supernode.npz`, identical to
`finalgraph/parent_degmatch_masks.npz` with the supernode map attached.

## Step 5. The local construction  (independent of steps 2-4)

```bash
python3 graphnets/construction/local/emergence_localrepair_standalone.py
```

One script (plus the shared `graphnets/construction/odd_cycle_witness.py`): builds its own 16,807-node parent, coarsens it, and
verifies both against recorded numbers. Outputs:
- `local/localrepair_parent.npz` — 16,807 / 277,319, with its colour masks
  (the audit's colour-respecting null, as the paper uses for the fine parents)
- `local/localrepair_quotient.npz` — 1,015 / 67,094
- `local/localrepair_quotient_audit.npz` — same graph, colourless layers

Needs nothing from the global pipeline. Can run first, last, or alongside.

## What you end up with

| graph | nodes | edges | built by | status |
|---|---|---|---|---|
| **8k parent** | **8,000** | **477,584** | step 1 | **reported** |
| **8k quotient** | **1,015** | **64,760** | step 1 | **reported** |
| block-wise quotient | 1,076 | 73,152 | step 1, blockwise/ | comparison |
| global parent | 16,807 | 337,983 | step 2 | input to steps 3 and 4 |
| final parent | 16,807 | 337,980 | step 3 | optional refinement |
| final quotient | 1,015 | 71,098 | step 3 | optional refinement |
| pre-swap quotient (v14) | 1,015 | 70,538 | step 4 | superseded |
| post-swap quotient (v146) | 1,015 | 70,538 | step 4 | superseded |
| feeder lift | 16,807 | 344,483 | step 4 | superseded |
| local parent | 16,807 | 277,319 | step 5 | comparison |
| local quotient | 1,015 | 67,094 | step 5 | comparison |
| Budapest (shipped) | 1,015 | 70,654 | — | reference |

---

# Part 2 — Measure them

Seven scripts, one interface: **one graph in, one JSON out.**

```bash
python3 graphnets/graphmetrics/connectome_audit_gold.py \
    --graph GRAPH --json audit.json --n-null 100 --n-null-rc 1000

python3 graphnets/graphmetrics/run_complexity.py        --graph GRAPH --json complexity.json
python3 graphnets/graphmetrics/run_controllability.py   --graph GRAPH --json controllability.json
python3 graphnets/graphmetrics/clique_census.py         --graph GRAPH --json cliques.json
python3 graphnets/graphmetrics/combinatorial_metrics_npz.py --graph GRAPH --json combinatorial.json
python3 graphnets/graphmetrics/richclub_other_graphs.py --graph GRAPH --json richclub.json
python3 graphnets/graphmetrics/skeleton_fractality.py   --graph GRAPH --json skeleton.json
```

`--graph` accepts `.npz` or `.gml` and is required in all seven. Give each run its
own `--json`.

| script | measures |
|---|---|
| `connectome_audit_gold.py` | the nine criteria vs degree-preserving nulls |
| `run_complexity.py` | graph energy, Estrada, Kirchhoff, off-diagonal complexity |
| `run_controllability.py` | average and modal controllability |
| `clique_census.py` | clique number, histogram peak, maximal cliques |
| `combinatorial_metrics_npz.py` | vertex cover, matching, Hoffman bound, bisection |
| `richclub_other_graphs.py` | rich-club curve, floored at 20 nodes |
| `skeleton_fractality.py` | box-covering fractality of the graph and of its skeleton |

Two things to know before running the audit, both in
`graphnets/graphmetrics/README.md`:

- The audit picks its null model from the graph. A file whose colour masks
  rebuild its edges (the 8k parent, `localrepair_parent.npz`) gets the
  colour-respecting null; anything else gets the generic one. For the local
  quotient, `localrepair_quotient.npz` and `localrepair_quotient_audit.npz`
  give the same audit; only the recorded `layers` field differs.
- Rich-club **counts** in the main article, the supplementary material and
  `docs/repository_notes.tex` are all the audit's own (every tested threshold, no
  minimum club size), printed with the longest run. `richclub_other_graphs.py`
  also reports counts restricted to thresholds with at least 20 nodes; those are
  no longer quoted. See `graphnets/graphmetrics/README.md`. The audit's PASS/FAIL
  verdicts are correct and reproducible on their own.

## Runtimes

The audit dominates everything else.

| graph | nulls | time |
|---|---|---|
| 1,015-node quotient | 100 + 1,000 rich-club | ~2 hours |
| 16,807-node parent | 100 | hours |
| 16,807-node parent | 1,000 | days |

The other five metrics are minutes at 1,015 nodes.

A quick check that the audit runs (`--n-null 2 --n-null-rc 2`) takes about 10-15
minutes on the quotient; with so few nulls the p < 0.05 criteria cannot pass, so
its verdicts are not meaningful.

on CPU   Intel Core i9-9940X — 14 cores / 28 threads, 3.3 GHz (4.5 boost), 19.7 MB L3
RAM   62 GB (33 GB available). 

## Metric verification (`graphnets/graphmetrics/onebyone/`)

`onebyone/` contains the verification of every metric the papers report.
Each metric is copied out of the script that produced the paper's number into
its own self-contained file, then run on a public network (or an exactly
specified graph) whose value for that metric is published, and the two are
compared.

- **Same code.** Copied functions are unchanged; `check_same_code.py SOURCE.py
  STANDALONE.py` compares each one with the original (AST, docstrings and
  comments ignored), and each standalone gives the same numbers as its source
  script on the same graph.
- **Published value.** `METRIC_CHECKS.txt` records, for every metric, the
  graph used, where the published value comes from (citation, URL, page or
  table), our value, and the verdict (SAME / CLOSE / DIFFERS). The status table
  at its top summarizes all 32.
- **Reference graphs.** `reference_graphs/` holds each downloaded network with
  its raw download and the converted `.npz`, plus the converters.

Every metric used in the papers matches at least one published measurement or
exact value. The one mismatch, `skeleton_fractality.py` calling the E. coli
network exponential where the literature reports it fractal, is not used in
the papers. Problems found in the source scripts are listed, unchanged, in
`METRIC_CHECKS.txt` ("PROBLEMS FOUND IN THE SOURCE SCRIPTS").

## Rich club with FDR, weighted rich club, betweenness hubs (`graphnets/graphmetrics/onebyone/`)

Four standalone scripts. They change no existing file: `connectome_audit_gold.py`,
`gold_rich_club.py` and `gold_betweenness_hubs.py` are untouched, and no scored
verdict changes. The three analysis scripts each write their own JSON, refuse to
overwrite one, and have a `--self-test`; `wrc_compare.py` only prints tables.

| script | what it does |
|---|---|
| `gold_rich_club_fdr.py` | binary rich club: every k tested, Benjamini-Hochberg FDR over all k, rich-club regime by the rule of Riedel et al. (2022) |
| `gold_rich_club_weighted.py` | weighted rich club (Opsahl et al. 2008; BCT `rich_club_wu`) of the 1,015-node quotient or Budapest, with the same FDR and regime; binary alongside, on the same nulls |
| `wrc_compare.py` | summary tables from a quotient run and a Budapest run of `gold_rich_club_weighted.py` |
| `gold_betweenness_hubs_sd.py` | betweenness hubs by the mean + 1 SD cutoff, with the audit's 2 × mean count alongside |

All commands below run from `graphnets/graphmetrics/onebyone/`.

### Rich club with FDR — `gold_rich_club_fdr.py`

- **Curve and nulls.** These are `gold_rich_club.py`'s, unchanged:
  - binary φ(k) = 2E>k / (N>k (N>k − 1)), on the whole graph;
  - degree-preserving nulls, 1,000 curves by default: the 100 main nulls (seeds
    `seed+1000+i`), then 900 more (seeds `seed+5000+j`).
- **Tested k.** Every k that is in the real curve and in every null curve, with
  null mean > 0.
- **Per-k test.** ρ = φ / mean φnull and p = (#{φnull ≥ φ} + 1) / (M + 1), where M
  is the number of null curves.
- **Correction.** BH over all tested k. A k is significant if its adjusted p is below
  `--alpha` and ρ > 1.
- **Regime.** The rule of Riedel et al. (2022), quoted in the docstring along with
  the readings taken where their text is not explicit.
- **Legacy verdict.** `gold_rich_club.py`'s three-consecutive-k verdict is kept
  unchanged, as `legacy_three_consecutive_k_verdict`.

```bash
python3 gold_rich_club_fdr.py --self-test
python3 gold_rich_club_fdr.py --graph GRAPH --json richclub_fdr.json
```

`--graph` takes `.npz` or `.gml`. The options and their defaults:

| option | default | meaning |
|---|---|---|
| `--n-null` | 100 | main nulls |
| `--n-null-rc` | 1000 | rich-club curves in all |
| `--seed` | 42 | base seed |
| `--workers` | 0 | 0 means min(6, CPUs − 2) |
| `--alpha` | 0.05 | FDR level |
| `--null-mode` | `audit` | `audit` prefers connected nulls, as the audit does; `unconstrained` keeps the first rewiring |

The JSON's `fdr_bh` block holds:
- the significant k and their consecutive ranges;
- the number of distinct node sets;
- the regime and its verdict;
- the p resolution, 1/(M + 1).

### Weighted rich club — `gold_rich_club_weighted.py`, `wrc_compare.py`

The script takes the graph by name, `quotient` or `budapest`. Export the quotient
files first.

- **Weights.**
  - The quotient has three:
    - `raw`: parent edges between the two supernodes (`cnew_coarse_w.npy`).
    - `axons`: the axon law of `bundles.py`, f(W) = round(W^0.05 (1 + (W−1)/11)^0.95),
      minimum 1. It is applied to each colour-pair bundle and summed per quotient edge.
    - `size_normalized`: raw / (|A||B|).
  - Budapest has one, `fibre_count_mean` (`bud_w.npy` row 0). The columns of
    `bud_w.npy` are in label-sorted edge order, not GML file order; `load()`
    re-pairs them and stops if the fibre lengths look scrambled (more than 25% of
    sampled triangles break the triangle inequality; the correct pairing gives
    17.6%). Results made before this fix (`wrc_budapest_1000_v2/v3`) had the
    weights on the wrong edges; see `wrc_results/SUPERSEDED_wrc_budapest_v2_v3.txt`.
  - Binary φ is always added.
- **Coefficient.** φw(k) = W>k / (sum of the E>k largest weights in the whole
  graph). When every edge is in the club, φw is 1 exactly.
- **Nulls.** Maslov-Sneppen double-edge swaps, 10 m successful swaps; each weight
  stays on its edge, as in BCT `randmio_und`. Null s uses seed `seed+1000+s`. In
  `audit` mode the first connected of up to 8 rewirings is kept. These are not the
  nulls of `gold_rich_club_fdr.py`.
- **Statistics.** `gold_rich_club_fdr.add_fdr_results`, unchanged.

```bash
(cd ../../construction/bilateral && python3 export_graphs.py)    # writes bilateral/graphs/
python3 gold_rich_club_weighted.py --self-test
python3 gold_rich_club_weighted.py --graph quotient --weights raw,axons --json wrc_quotient.json
python3 gold_rich_club_weighted.py --graph budapest --json wrc_budapest.json
python3 wrc_compare.py --quotient wrc_quotient.json --budapest wrc_budapest.json
```

The options and their defaults:

| option | default | meaning |
|---|---|---|
| `--n-null` | 1000 | null graphs |
| `--seed` | 42 | base seed |
| `--workers` | CPUs − 1 | null workers |
| `--alpha` | 0.05 | FDR level |
| `--null-mode` | `audit` | `audit` or `unconstrained` |
| `--weights` | all | comma list of the weightings to run |
| `--root` | two levels up | the `graphnets/` directory |

The results do not depend on `--workers`. The quotient with `raw,axons` and 1,000
nulls took 554 s on 20 workers (the CPU under Runtimes).

`wrc_compare.py` needs both JSONs. It recomputes the real curves from the graphs and
checks them against the JSONs, then prints:
- per weighting: the significant k, the regime and the largest ρ;
- ρ at matched club sizes of 500, 250, 150, 100, 50 and 20 nodes;
- the two-node clubs;
- where the heavy edges sit relative to the hubs.

The runs behind the paper's Discussion are in `wrc_results/`, each with its log:
`wrc_quotient_raw_axons_1000_v3.json` and `wrc_budapest_1000_v3.json`.
`python3 wrc_compare.py --quotient wrc_results/wrc_quotient_raw_axons_1000_v3.json
--budapest wrc_results/wrc_budapest_1000_v3.json` prints every number quoted there.

### Betweenness hubs — `gold_betweenness_hubs_sd.py`

This count is descriptive, not one of the nine scored criteria.
- **Betweenness.** As in the audit: Brandes' algorithm, normalized by
  (n − 1)(n − 2)/2, on the whole graph.
- **Hub.** A node with betweenness > mean + SD (population SD, ddof = 0). This is the
  cutoff of Lord et al. (2016) and Oldham & Fornito (2019).
- **Legacy count.** The audit's count, betweenness > 2 × mean, is reported alongside
  as `n_hubs_legacy`. The audit itself still uses 2 × mean.

```bash
python3 gold_betweenness_hubs_sd.py --self-test
python3 gold_betweenness_hubs_sd.py --graph GRAPH --json bh_sampled.json                  # 200 sampled sources, seed 42, as in the audit
python3 gold_betweenness_hubs_sd.py --graph GRAPH --k 0 --workers 8 --json bh_exact.json  # exact: every node a source
```

The JSON holds:
- the mean, SD, maximum and both cutoffs;
- the hub lists under both rules;
- the top nodes;
- the betweenness of every node.

Sampling moves the counts, so report the exact values.

