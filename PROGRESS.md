# Progress

## Version 2: CS2 (done)

- [x] Found three CS2 sources on Hugging Face
- [x] Fixed the parser on real CS2 demos; it agrees with an independent analysis on 16,510 of 16,511 rounds
- [x] New features: walking distances learned from movement, bomb position, grenades, weapons
- [x] Downloaded and parsed the sample: 1,106 usable maps
- [x] Removed duplicates, a hostage map and rounds that never counted, then retrained
- [x] Beats both baselines and the CS:GO-trained version 1 on later CS2 matches
- [x] Ablation, learning curve and player ranking
- [x] README, DECISIONS and write-up rewritten for CS2

## Ideas for later

- Tell the model when a defuse is in progress
- Give credit for utility

Version 1 (trained on CS:GO data from ESTA) is in the git history up to commit e717052.
