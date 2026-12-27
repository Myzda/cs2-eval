# Decisions

One line of reasoning each.

## Data
- **Four public CS2 datasets from Hugging Face** (listed in the README). All are ungated and state a licence. Skipped: `aldigobbler/cs2demos` (no licence), `PriceWang/cs2dem` (needs the owner's approval), `dkmgaming/cs2-demos` (matchmaking, not professional).
- **Version 1 used CS:GO data (ESTA)** because the CS2 dataset first planned no longer exists. It is in the git history up to commit e717052.
- **The split is by HLTV match id**, which grows over time. Demos carry no date. The main test (`newest`) is every match from 2398500 on, later than all training matches. The tournament matches used to test earlier versions stay out of training as a second test (`test`).
- **Every usable map is used,** 4,904 in all. Version 3 used a sample of 1,106.
- **Demos are parsed and deleted one by one**, since the full set is over 1 TB.
- **Duplicates are found by their kills, not their names.** Two test maps had been uploaded twice under different names.
- **Maps split into several files, hostage maps and maps with fewer than 10 valid rounds are left out.**
- **The two manifests are committed, the rest of `data/` is not.** They are small and record exactly which files were used.

## Parsing
- **demoparser2 only, no awpy.** Its built-in win-probability model and map files are not needed.
- **Training and tests use only rounds that are 5v5 at freeze end.** The app also rates rounds with four players in a team, because the test in `reports/matchmaking.md` showed that it works. Warmup, knife and incomplete rounds are always dropped.
- **Rounds keep their number from the scoreboard**, and the final score is read from it, so a round left out changes neither.
- **Rounds that never reached the scoreboard are dropped.** If a later round starts from the same total score, the earlier one was a knife round or was replayed. This caught 13 rounds the knife-kill rule missed.
- **The bombsite comes from the planter's callout**, because the event's `site` is only an entity number. Without a callout, the closest site is used.

## Features
- **State comes from the last twice-a-second snapshot plus every event since.** HP never rises and nobody revives, so an event's before and after states differ only by that event.
- **States already decided by the rules are left out of training and testing.** They are trivial and would flatter the metrics.
- **Walking distances are learned from player movement** in the training matches, not from the game's navigation files. For an unknown map they come from the match itself.
- **Grenade counts and the bomb's position before the plant are kept although they do not help.** Leaving them out changed cross-validated log loss by 0.0003 or less. Walking distances matter most of these features (0.0033).
- **Eight groups of context features were tested, two are used:** trading and positioning. Each was added on its own, judged on training matches the model had not seen, and kept only if the whole 95% interval was an improvement. See reports/features.md. This was done on version 3's smaller training set and not repeated.
- **The group test was changed once.** The first version judged on a single fifth of the training matches and passed nothing, although the model's errors were clearly linked to several features. The second cross-validates over all training matches and compares sides as T minus CT. Both results are in the report. The test set was not used for either.
- **Line of sight is estimated from where players walked**, since map geometry is not in a demo. A line that stays over walked ground counts as open. It is weak on Nuke, whose floors overlap.
- **"What a team knows" uses only what it could know at that moment:** enemies its players saw, shot, damaged or were damaged by. A test cuts rounds off halfway and checks that no feature changes.
- **Money at the last tick of a round is ignored**, because it already contains the reward for the result.
- **Score difference is T rounds minus CT rounds** at the start of the round.
- **CounterStrike-25K is converted from its published game data**, not from demos (`cs25k.py`, `scripts/download_cs25k.py`). On three matches that are in both sources, the model's predictions differ by 0.04 to 0.15 percentage points on average. Its licence (CC BY-NC 4.0) forbids commercial use.

## Model
- **LightGBM** over XGBoost: native categories and missing values, small text model file.
- **Neural networks are averaged with LightGBM** in log odds, with two thirds of the weight on the networks. On training matches they had not seen, LightGBM scored 0.4270, the networks 0.4244 and the average 0.4234.
- **The networks see ten players, not two teams.** Each player is described by 36 numbers, and a pairwise layer looks at every two players together: distance, who faces whom, height. This replaced a simple network on LightGBM's own features.
- **Five networks, each trained without a different fifth of the matches.** Together they are the final model, and each one gives fair predictions for the matches it did not see, so the weight and the calibration check needed no extra training.
- **Size and training time were chosen on one fifth of the training matches.** Wider, deeper and longer-trained networks were no better.
- **Left out because they did not help:** how players did earlier in the match, how strong players are from earlier matches (0.0002), and a correction for the recent T win rate (0.0000).
- **The networks run in NumPy.** PyTorch is only needed for training.
- **The networks have no monotone constraints.** In 60 training matches, 0.06% of kills cost the killer's side more than a point.
- **Monotone constraints** (LightGBM) on players, HP, armor, equipment, weapons and grenades. Without them noise can make a kill look bad for the killer. Cross-validated cost is in reports/model.md.
- **Platt scaling only if it helps** on training matches the model had not seen. Isotonic was rejected because its flat steps would give many events exactly zero WPA.
- **Matchmaking gets a correction of one number.** For demos that say they are Premier or Competitive, the log odds are multiplied by 0.82 (`MATCHMAKING_SLOPE`), learned on 284 matchmaking matches. More detailed corrections were not clearly better. Run `scripts/test_matchmaking.py` and `scripts/report_matchmaking.py` again after retraining, because a new model may need another number.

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

## Licence
- **PolyForm Noncommercial for the code, CC BY-NC 4.0 for the model.** Commercial use of the code stays with the owner. The model has to be non-commercial because of CounterStrike-25K; a commercial version needs retraining without it.

## Report and app
- **The installers bring their own Python** (through `uv`, pinned by checksum) and keep everything in one folder, so nothing else on the computer changes. GitHub tests them on Windows, Mac and Linux whenever they change.
- **The app reads the trees itself** (`trees.py`), because LightGBM needs extra software on a Mac. The answers are the same to 15 digits.
- **The HTML report embeds plotly.js** (about 5 MB) so it opens offline.
- **The replay prefers Valve's own radar images** and falls back to maps drawn from player movement. Valve's images are downloaded to the user's cache from a pinned, checksummed package and are never in this repository. `CS2EVAL_DRAWN_MAPS=1` turns them off.
- **Lines of fire end where the bullet did, as far as that is known.** Demos give each bullet's start and direction, with recoil, and say who was hit, so a hit ends at that player. For a miss, a small grid for each map (`reach.py`) says where bullets can fly: where players walked, and where several real kills were shot through. On matches the grids have not seen, 1 to 3% of real kills would have been cut short. Ends of misses are estimates.
- **The flash countdown shows only the time a player sees nothing.** The demo's flash duration includes a fade of about three seconds, so 4.9 s means 1.9 s fully blind. The fade is drawn, not counted. The model still gets the full duration, as it did in training.
- **The sample in `samples/` is one parsed test-set match**, so the README steps and tests work without downloading data.
