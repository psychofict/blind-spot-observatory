# Blind Spot Observatory

**A satellite map can show tree cover where a gardener grows food. Both accounts can be right.**

The [Berlin prototype](src/observe.py) uses a 2026 image and still forces a choice. An OpenStreetMap allotment takes priority over the land cover underneath it. The proposed observatory would keep both layers visible. Who decides what a public map can show?

[Explore the Berlin figure](figs/allotments.png) · [Play the 24-second listening study](study/One-Note-Stops.mp4) · [Inspect all 60 scored runs](results/results.json)

## Start with the two ponds

![Berlin study area. The satellite image, predicted allotments in red with mapped boundaries in black, and total uncertainty in blue.](figs/allotments.png)

In the middle panel, find the red patch inside the black outline between the two ponds on the left. Compare it with the larger red patch to its right. Both are predictions. The black lines come from OpenStreetMap. Darker blue means more total uncertainty. Which site would you check first? What would you ask a gardener?

The panels cannot establish whether anyone grew food at either site.

## One note stops

A low note represents tree cover. A higher note represents a shared account of cultivation. At 14 seconds the gardener withdraws the account. The higher note stops and the low one continues. What changed in the garden?

[Watch the study with sound](study/One-Note-Stops.mp4) or [read the proposed test](study/Listening-test.md). The scene, garden and account are fictional. This AI-assisted illustration uses synthesised tones. It contains no field data, participant testimony or test results.

## A second study with real Berlin data

[Watch the 28-second map scan](figs/berlin.mp4) · [Follow its 44 samples](figs/berlin.csv)

At **6 seconds**, the model predicts an allotment. A high bell means the point also lies inside an OpenStreetMap allotment. At **18 seconds**, almost the same note sounds without the bell. The model predicts another garden with little disagreement, but the point lies outside the outlines. Which place would you visit first? What would you ask the gardener?

The scan samples every other 10 m cell from west to east in a held-out block chosen for its high share of mapped gardens. The route deliberately crosses a disagreement between sources. Each half-second note represents one prediction. Its pitch identifies the class. As the ten models disagree more, two pitches move further apart. Higher bars show the same change. Red marks an allotment prediction. The dark strip under the bars follows the bell.

The audio is synthesised directly from [the map](src/listen.py). It contains no field recordings or testimony. Missing observations would leave a silent step. All 44 samples here have data. The CSV gives each onset, zero-based row and column, class, normalised disagreement and outline membership.

## What runs today

Ebenezer Tarubinga’s working prototype uses one Sentinel-2 scene of central Berlin from 26 June 2026, ESA WorldCover 2021 and OpenStreetMap. With ten labelled pixels for each of six classes, self-training improved mean allotment F1 from 0.359 to 0.404 in ten paired draws. Each draw improved. The test measures agreement with held-out mapped outlines. Cultivation requires a separate local check.

## What the maps measure

In this Berlin window, 160,840 of 177,731 cells inside the reference outlines have a WorldCover tree label (90.5%). WorldCover describes land cover in 2021. The OpenStreetMap outlines describe land use in December 2026. The dates differ, and a tree and a garden can share a place. The classifier must choose one label. Its failures expose the cost of that choice.

![True colour, predicted classes, disagreement across ten models and uncertainty within each model](figs/overview.png)

Total uncertainty is the entropy of the average prediction. Average entropy within models measures how widely each spreads its probabilities. The difference measures disagreement across models. Each quantity is divided by the log of six, the number of classes. Neither the cause of uncertainty nor the correctness of a prediction can be inferred from these layers alone.

## Comparing predictions with OpenStreetMap

Allotment F1 balances precision and recall against the mapped outlines. The table gives the mean and sample standard deviation for ten paired draws of labelled pixels on one fixed split. Each pair uses identical draws, unlabelled pools and bootstrap samples. The difference is one round of confidence-weighted self-training.

| Pixels per class | Examples alone | Self-training | Paired gain | Draws improved |
|---|---|---|---|---|
| 5 | 0.314 ± 0.102 | 0.327 ± 0.137 | +0.013 ± 0.048 | 6 of 10 |
| 10 | 0.359 ± 0.065 | 0.404 ± 0.079 | +0.046 ± 0.031 | 10 of 10 |
| 25 | 0.406 ± 0.064 | 0.459 ± 0.086 | +0.053 ± 0.028 | 10 of 10 |

![Allotment agreement across three training sizes](figs/examples-f1.png)

The pictures and Berlin scan use the first self-trained draw at ten examples per class, 60 labelled pixels in total. This draw scored 0.302 F1. Across 1,267,000 scored cells, the model predicted 39,451 garden cells inside the outlines and 147,003 outside. It missed 35,454 inside. Just 41,030 of the outside predictions (28%) exceeded 0.5 total uncertainty. Reviewing just the high-uncertainty locations would skip most of these mismatches.

The [run file](results/results.json) also reports agreement on WorldCover’s five selected classes outside the outlines. The calculation excludes 1,630 test cells with no selected base label. These results measure agreement on one scene. Ten draws describe sensitivity to label selection. Another season or city could give different results.

### WorldCover agreement outside the outlines

Each entry reports the mean and sample standard deviation across the same ten draws.

| Pixels per class | Examples alone | Self-training | Paired gain | Draws improved |
|---|---|---|---|---|
| 5 | 0.627 ± 0.055 | 0.658 ± 0.068 | +0.031 ± 0.022 | 9 of 10 |
| 10 | 0.649 ± 0.049 | 0.685 ± 0.049 | +0.036 ± 0.016 | 10 of 10 |
| 25 | 0.710 ± 0.038 | 0.743 ± 0.040 | +0.033 ± 0.008 | 10 of 10 |

## What changes on a coarser grid

![WorldCover tree cells before and after aggregation with reclassified cells highlighted in orange](figs/resolution-gap.png)

The simulation gives each 3 by 3 group the most frequent WorldCover class. The lower code wins ties. Of 11,983 connected tree patches, 60% are smaller in area than one 30 m cell. About 1,483 hectares of cells originally labelled trees change class. That is the gross area reclassified away from trees. Other cells gain the tree label. The source is WorldCover throughout.

## How the model works

The Sentinel-2 L2A scene `S2C_33UUU_20260626_0_L2A` covers central Berlin on 26 June 2026. The window spans 13.25–13.55° E and 52.44–52.58° N, resampled to 1,602 by 2,070 cells. The scene classification masks cloud, shadow, cirrus, saturation and empty cells. The [reference data](reference/) supply the garden class, which takes precedence over WorldCover trees, grass, crops, built land and water.

Ten logistic regressions use spectral bands, vegetation, water and built-up indices, and neighbourhood statistics. Each model resamples the labelled pool. It scores 20,000 training cells and, for self-training, adds predictions above its median confidence, weighted by 0.3 times confidence. This tests a simple idea from [CW-BASS](https://github.com/psychofict/CW-BASS). The deep segmentation architectures of CW-BASS and [FARCLUSS](https://github.com/psychofict/FARCLUSS) remain separate research.

The split alternates 1.6 km blocks. Labelled and scored cells are buffered ten pixels inside their blocks. The unlabelled pool uses the full training blocks. Neighbourhood features can share context near boundaries, and a garden may span blocks. The test cannot establish transfer to independent sites.

## A contribution is a decision

The [record examples](record/examples.json) are fictional. They show how a contributor could describe a measurement, interpretation, local account or speculation. The proposed live interface would remove withdrawn reports from the map and score. Open licences already granted would still cover downloaded copies. The [schema](record/contribution-0.1.schema.json) records the basis, source layers, review and withdrawal. It is a draft format. It does not enforce publication choices.

## Proposed fellowship work

The proposal for the Mozilla Fellowship with LAS Art Foundation starts with a question for a Berlin allotment group. Could a dated local account change which site they would check first? The group could choose a better question, appoint reviewers and decide which observations may be shared.

The proposed 2027 pilot would show cover and use separately. A contributor could set distinct permissions for public location, sound and model training. The [listening test](study/Listening-test.md) would compare the same captioned film with and without audio. A possible second test in Bulawayo would depend on local interest and agreement. A public performance in Berlin is a proposal.

## Reproduce the study

Use Python 3.12 and FFmpeg with H.264 and AAC for the Berlin scan. One Note Stops is a separate, pre-rendered illustration. The included December 2026 allotment extract fixes the reference boundaries. Fetching the imagery requires internet access.

```sh
python -m pip install -r requirements.txt
mkdir -p data out figs
python src/fetch.py data
python src/observe.py data out
python src/figures.py data out figs
python src/listen.py data out figs
python -m unittest discover -s tests
```

The model script creates 60 scored runs and one full map in `out/`. To compare with later boundaries, use `python src/fetch.py data-new --refresh` and a separate output directory. A failed refresh stops before writing a new dataset.

## Attribution

The [Apache 2.0 licence](LICENSE) covers the code. The Berlin figures, scan and tables use the following sources.

Contains modified Copernicus Sentinel data (2026), obtained through Element 84 Earth Search. ESA WorldCover 2021 v200 © ESA WorldCover project 2021 contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Allotment outlines © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [the extract and selection rules](reference/README.md).
