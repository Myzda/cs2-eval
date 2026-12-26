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
- **Grenade counts and the bomb's position before the plant are kept although they do not help.** Leaving them out changed cross-validated log loss by 0.0002 or less. Walking distances matter most of the new features (0.0032).
- **Score difference is T rounds minus CT rounds** at the start of the round.

## Model
- **LightGBM** over XGBoost: native categories and missing values, small text model file.
- **Monotone constraints** on players, HP, armor, equipment, weapons and grenades. Without them noise can make a kill look bad for the killer. Cross-validated cost is in reports/model.md.
- **Platt scaling only if it helps** on the newest 15% of training matches. Isotonic was rejected because its flat steps would give many events exactly zero WPA.

## WPA
- **The rules override the model once a round is decided** (a side eliminated, or a defuse), so the winning play gets the full remaining change.
- **The hit that kills is part of the kill**, not a separate damage event.
- **Kill credit:** a teammate whose flash blinded the victim gets 15%. The rest is split among the killer and teammates by HP damage dealt to the victim. The victim is debited the full value.
- **Damage assisters are paid twice on purpose:** once for the win probability their damage moved, and again for their share of the kill, as the plan asks. The total still adds up.
- **Accounting uses the acting side only.** Victim debits mirror the credits, so counting both would double every event.
- **Teamkills and self damage** are charged to the player responsible; a teamkilled player loses nothing.
- **Deaths and damage from the bomb explosion are not scored**, because the round is already lost at that point. CS2 gives them an empty weapon name, so they are recognised by the bomb timer. That change goes to the unattributed bucket.
- **A blunder** is a top-10 swing against a side that had at least a 60% chance just before it.

## Report and app
- **The HTML report embeds plotly.js** (about 5 MB) so it opens offline.
- **The sample in `samples/` is one parsed test-set match**, so the README steps and tests work without downloading data.
