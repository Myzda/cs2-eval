# Progress

- [x] M1 Setup: pytest runs
- [x] M2 Parse one demo: `scripts/show_match.py`, `reports/figures/kill_positions.png`
- [x] M3 Dataset: 300 maps, 348,361 rows, `reports/dataset.md`
- [x] M4 Model: beats both baselines on log loss and Brier, `reports/model.md`
- [x] M5 WPA: accounting holds in every round of all 57 test maps, `reports/example_match.md`
- [x] M6 Report: `cs2eval analyze` runs on a test-set match
- [x] M7 App: starts headless, smoke test passes
- [x] M8 Polish: README and write-up, checked on a fresh clone
- [x] S2 (stretch) WPA against kills per round, `reports/ranking.md`

## Open

- **The `.dem` path has not been run on a real CS2 demo.** The CS2 dataset was unavailable (see DECISIONS.md), so M2 and M6 were checked on ESTA files, and the CS2 parser on simulated demoparser2 output. To close this: run `cs2eval analyze` on any CS2 demo.
- S1 (navigation-mesh distances) and S3 (duel model) were not started. Both are optional.
