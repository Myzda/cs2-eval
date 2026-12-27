# Progress

## Version 4: all the data and ten-player networks (done)

- [x] Simple neural network averaged with LightGBM
- [x] Converter for the CounterStrike-25K dataset, checked against demos of the same matches
- [x] Downloaded the remaining demos and the new dataset: 4,904 usable maps
- [x] Retrained on all of it, with the newest matches kept aside as a fresh test
- [x] Networks that see all ten players; better on unseen matches, so they replaced the simple one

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

## Ideas for later

- Team strength in the map-winning model (it did not help the round model)
- Real map geometry for lines of sight
- Try the fully blind time instead of the whole flash duration in the model
- Give credit for utility

Version 1 (trained on CS:GO data from ESTA) is in the git history up to commit e717052.
