# Decisions

One line of reasoning each.

## Data
- **ESTA instead of the CounterQuant CS2 dataset.** On 26 Dec 2026 the Hugging Face repo `KEDevO/CounterQuant-CS2-Demos` returned "Repository Not Found" (401), its author's page listed one unrelated dataset, and a search found no copy. The plan names ESTA as the fallback.
- **Other CS2 demo sets were not used.** The plan limits data to the two named sources.
- **300 maps, picked by seeded shuffle.** Dates are only known after opening a file, so a random sample is the simplest way to spread over months and maps.
- **ESTA revision is pinned** and only file names are listed (blobless git clone), so nothing but the sampled files is downloaded.
- **`data/manifest.csv` is committed, the rest of `data/` is not.** It is small and records exactly which files were used.
- **de_train is kept.** It was in Active Duty until May 2021, inside the data's date range.

## Parsing
- **demoparser2 only, no awpy.** The plan allows either; current awpy is 3.x, not the 2.x the plan names, and its built-in win-probability model is not needed.
- **One set of canonical tables for both sources**, so features, model and WPA have a single code path.
- **The round end is moved to the deciding event for ESTA.** Its `endTick` is often one tick before the last kill, and about 3 seconds early in the last round of a half, which dropped round-winning kills.
- **Events after the round is decided are ignored.** They cannot change who won.
- **Rounds that are not 5v5 at freeze end are dropped**, along with warmup, knife and incomplete rounds.
- **CS2 bomb site comes from the planter's callout**, because the event's `site` is only an entity number.

## Features
- **State comes from the last 2 Hz snapshot plus every event since.** HP never rises and nobody revives, so an event's before and after states differ only by that event.
- **States already decided by the rules are left out of training and testing.** They are trivial and would flatter the metrics.
- **Bombsite position is the median planter position over all parsed maps.** It is map geometry, not an outcome, so it leaks nothing. For an unknown map the match's own plants are used.
- **Score difference is T rounds minus CT rounds** at the start of the round.

## Model
- **LightGBM** over XGBoost: native categories and missing values, small text model file.
- **Monotone constraints** on players, HP, armor, equipment, helmets and defusers. Without them noise can make a kill look bad for the killer. Cross-validated cost is in reports/model.md.
- **Platt scaling only if it helps** on the newest 15% of training matches. Isotonic was rejected because its flat steps would give many events exactly zero WPA.
- **The date cut falls on a day boundary**, so the split is about, not exactly, 80/20.

## WPA
- **The rules override the model once a round is decided** (a side eliminated, or a defuse), so the winning play gets the full remaining change.
- **The hit that kills is part of the kill**, not a separate damage event.
- **Kill credit:** a teammate whose flash blinded the victim gets 15%. The rest is split among the killer and teammates by HP damage dealt to the victim. The victim is debited the full value.
- **Damage assisters are paid twice on purpose:** once for the win probability their damage moved, and again for their share of the kill, as the plan asks. The total still adds up.
- **Accounting uses the acting side only.** Victim debits mirror the credits, so counting both would double every event.
- **Teamkills and self damage** are charged to the player responsible; a teamkilled player loses nothing.
- **Deaths from the bomb explosion are not scored**, because the round is already lost at that point. That change goes to the unattributed bucket.
- **A blunder** is a top-10 swing against a side that had at least a 60% chance just before it.

## Report and app
- **The HTML report embeds plotly.js** (about 5 MB) so it opens offline.
- **The sample in `samples/` is one test-set match cut down to the fields used**, so the README steps and tests work without downloading data.
