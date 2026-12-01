# Test fixtures

- `jgl009.mtx`: copied from the ILS authors' repository,
  https://github.com/AlejandraCasado/DROMDP (`code/instances/HB/jgl009.mtx`), read on 2026-11-26.
  It is a "general" MatrixMarket file: diagonal entries and both (i,j) and (j,i) appear,
  so it exercises self-loop removal and duplicate merging. The repository has no license
  file; keep this copy for local testing only and do not redistribute it with our code.
- `house.mtx`, `house.col`, `house.edges`: the same 5-vertex "house" graph (a 4-cycle
  1-2-3-4 with a roof vertex 5 joined to 1 and 2) in the three supported formats,
  with deliberate duplicates and a self-loop. All three must load as the same graph.
