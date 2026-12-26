# Progress

## Version 2: CS2 (in progress)

- [x] Found CS2 sources: `blanchon/cs2_dataset_demo`, `skkwowee/chimera-cs2`, `cs2povarchive/cs2-demos` on Hugging Face
- [x] Fixed the parser on real CS2 demos; it matches an independent analysis round by round
- [x] New features: walking distances learned from movement, bomb position, grenades, weapons
- [ ] Download and parse about 1,100 maps (`python scripts/download_data.py`, resumable)
- [ ] `python -m cs2eval.dataset`, `train`, `ablation`, `ranking`
- [ ] Rewrite README, DECISIONS and write-up for CS2

Version 1 (trained on CS:GO data from ESTA) is in the git history up to commit e717052.
