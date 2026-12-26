# Progress

## Version 3: context, map-winning model and 2D replay (done)

- [x] 2D replay website, with Valve's radar images and drawn maps as fallback
- [x] Demos parsed again to save money, loss streaks, view directions, sightings, ammo, smokes, fires and flashes
- [x] Defuses in progress are part of the state
- [x] Eight groups of context features tested on unseen training matches; trading and positioning are used
- [x] Map-winning model with economy, shown as a second bar
- [x] Round model averaged with a small neural network
- [x] Chess-style play labels in the replay, report and app

## Version 2: CS2 (done)

- [x] Found three CS2 sources on Hugging Face
- [x] Fixed the parser on real CS2 demos; it agrees with an independent analysis on 16,510 of 16,511 rounds
- [x] New features: walking distances learned from movement, bomb position, grenades, weapons
- [x] Downloaded and parsed the sample: 1,106 usable maps
- [x] Removed duplicates, a hostage map and rounds that never counted, then retrained
- [x] Beats both baselines and the CS:GO-trained version 1 on later CS2 matches
- [x] Ablation, learning curve and player ranking
- [x] README, DECISIONS and write-up rewritten for CS2

## Bigger retrain (in progress)

- [x] Simple neural network averaged with LightGBM
- [x] Converter for the CounterStrike-25K dataset, checked against demos of the same matches
- [ ] Download the remaining demos and the new dataset
- [ ] Retrain on all of it, with the newest matches kept aside as a fresh test
- [ ] Ten-player network, kept only if it is better on unseen matches

## Ideas for later

- Team strength in the map-winning model
- Real map geometry for lines of sight
- Give credit for utility

Version 1 (trained on CS:GO data from ESTA) is in the git history up to commit e717052.
