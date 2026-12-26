# Decisions

One line of reasoning each.

## Data
- **Three public CS2 datasets from Hugging Face** (listed in the README). All are ungated and state a licence. Skipped: `aldigobbler/cs2demos` (no licence), `PriceWang/cs2dem` (needs the owner's approval), `dkmgaming/cs2-demos` (matchmaking, not professional).
- **Version 1 used CS:GO data (ESTA)** because the CS2 dataset first planned no longer exists. It is in the git history up to commit e717052.
- **The split is by HLTV match id**, which grows over time. Demos carry no date. Matches from 2394000 on are the test set: CAC 2026, the Cologne Major and a few later ones.
- **900 training and 220 test maps were sampled** with a fixed seed. The learning curve in reports/ablation.md is nearly flat by then: doubling the matches last gained 0.003.
- **Demos are parsed and deleted one by one**, since the full set is over 500 GB.
- **Duplicates are found by their kills, not their names.** Two test maps had been uploaded twice under different names.
- **Maps split into several files, hostage maps and maps with fewer than 10 valid rounds are left out.**
- **`data/manifest.csv` is committed, the rest of `data/` is not.** It is small and records exactly which files were used.

## Parsing
- **demoparser2 only, no awpy.** Its built-in win-probability model and map files are not needed.
- **Rounds that are not 5v5 at freeze end are dropped**, along with warmup, knife and incomplete rounds.
- **Rounds that never reached the scoreboard are dropped.** If a later round starts from the same total score, the earlier one was a knife round or was replayed. This caught 13 rounds the knife-kill rule missed.
- **The bombsite comes from the planter's callout**, because the event's `site` is only an entity number. Without a callout, the closest site is used.

## Features
- **State comes from the last twice-a-second snapshot plus every event since.** HP never rises and nobody revives, so an event's before and after states differ only by that event.
- **States already decided by the rules are left out of training and testing.** They are trivial and would flatter the metrics.
- **Walking distances are learned from player movement** in the training matches, not from the game's navigation files. For an unknown map they come from the match itself.
- **Grenade counts and the bomb's position before the plant are kept although they do not help.** Leaving them out changed cross-validated log loss by 0.0002 or less. Walking distances matter most of these features (0.0024).
- **Eight groups of context features were tested, two are used:** trading and positioning. Each was added on its own, judged on training matches the model had not seen, and kept only if the whole 95% interval was an improvement. See reports/features.md.
- **The group test was changed once.** The first version judged on a single fifth of the training matches and passed nothing, although the model's errors were clearly linked to several features. The second cross-validates over all training matches and compares sides as T minus CT. Both results are in the report. The test set was not used for either.
- **Line of sight is estimated from where players walked**, since map geometry is not in a demo. A line that stays over walked ground counts as open. It is weak on Nuke, whose floors overlap.
- **"What a team knows" uses only what it could know at that moment:** enemies its players saw, shot, damaged or were damaged by. A test cuts rounds off halfway and checks that no feature changes.
- **Money at the last tick of a round is ignored**, because it already contains the reward for the result.
- **Score difference is T rounds minus CT rounds** at the start of the round.
- **CounterStrike-25K is converted from its published game data**, not from demos (`cs25k.py`, `scripts/download_cs25k.py`). On three matches that are in both sources, the model's predictions differ by 0.04 to 0.15 percentage points on average. Its licence (CC BY-NC 4.0) forbids commercial use.

## Model
- **LightGBM** over XGBoost: native categories and missing values, small text model file.
- **A small neural network is averaged with LightGBM.** Alone it is no better in cross-validation, but the average gains 0.0021 log loss. Averaging two LightGBM models gains only 0.0003, so the gain comes from the network being a different kind of model.
- **The network runs in NumPy.** PyTorch is only needed for training.
- **The network has no monotone constraints.** In 60 training matches, 0.04% of kills cost the killer's side more than a point, fewer than with LightGBM alone (0.11%).
- **Monotone constraints** (LightGBM) on players, HP, armor, equipment, weapons and grenades. Without them noise can make a kill look bad for the killer. Cross-validated cost is in reports/model.md.
- **Platt scaling only if it helps** on the newest 15% of training matches. Isotonic was rejected because its flat steps would give many events exactly zero WPA.

## Match-winning model
- **The score's value is worked out exactly** from each map's T win rate (first to 13, overtime in blocks of six), then adjusted by the round model and the economy. A free-form model on the same inputs is compared in reports/match_model.md.
- **Economy is used here although the round model does better without it**, as money mainly decides the rounds that follow.
- **Teams are treated as equally strong.** The model does not know who is playing.

## WPA
- **The rules override the model once a round is decided** (a side eliminated, or a defuse), so the winning play gets the full remaining change.
- **The hit that kills is part of the kill**, not a separate damage event.
- **Kill credit:** a teammate whose flash blinded the victim gets 15%. The rest is split among the killer and teammates by HP damage dealt to the victim. The victim is debited the full value.
- **Damage assisters are paid twice on purpose:** once for the win probability their damage moved, and again for their share of the kill, as the plan asks. The total still adds up.
- **Accounting uses the acting side only.** Victim debits mirror the credits, so counting both would double every event.
- **Teamkills and self damage** are charged to the player responsible; a teamkilled player loses nothing.
- **Deaths and damage from the bomb explosion are not scored**, because the round is already lost at that point. CS2 gives them an empty weapon name, so they are recognised by the bomb timer. That change goes to the unattributed bucket.
- **Play labels** (brilliant to blunder) are given after the match by fixed thresholds in `plays.py`. The thresholds are choices, not something the model learned.
- **A death is only labelled a mistake if no teammate was in place to trade it.** Otherwise every lost duel would be a blunder. The last player alive is never blamed for this.
- **A defuse is labelled once, when it lands,** for everything it added since it began. An abandoned defuse earns no label.

## Report and app
- **The HTML report embeds plotly.js** (about 5 MB) so it opens offline.
- **The replay prefers Valve's own radar images** and falls back to maps drawn from player movement. Valve's images are downloaded to the user's cache from a pinned, checksummed package and are never in this repository. `CS2EVAL_DRAWN_MAPS=1` turns them off.
- **The sample in `samples/` is one parsed test-set match**, so the README steps and tests work without downloading data.
