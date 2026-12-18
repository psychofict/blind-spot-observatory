# Blind Spot Observatory

A satellite map can show tree cover where a gardener grows food. Both accounts can be right.

[**Download One Note Stops** · MP4, 6.1 MB, 24 seconds with sound](https://github.com/psychofict/blind-spot-observatory/raw/refs/heads/main/study/One-Note-Stops.mp4) &nbsp; · &nbsp; [Explore the Berlin map](figs/allotments.png) &nbsp; · &nbsp; [Inspect the results](results/results.json)

[![A fictional gardener reports food growing under trees. Two separate lines represent tree cover and a shared account of cultivation.](study/One-Note-Stops.jpg)](https://github.com/psychofict/blind-spot-observatory/raw/refs/heads/main/study/One-Note-Stops.mp4)

**At 14 seconds, one note stops. What changed in the garden?**

When the gardener withdraws the report at 14 seconds, the high note stops and the low note for tree cover continues. We know what changed on the map. Whether anyone stopped growing food remains an open question.

[Listening test and transcript](study/Listening-test.md)

## Try the withdrawal

Run this from the project folder with Python 3. It needs no additional packages or network connection.

```sh
python3 src/withdrawal.py
```

The [replay](src/withdrawal.py) reads a fictional contribution. It computes the map layers, musical cues and eligibility for a future training set at three points in the film.

| Time | Land cover | Shared use | Sound | Training |
|---|---|---|---|---|
| 0 s | Trees | No report | Low note | Excluded |
| 5 s | Trees | Food grown under trees | Both notes | Excluded |
| 14 s | Trees | No report | Low note | Excluded |

At 5 seconds the gardener shares a category and a sound cue while withholding the precise location and permission to train. In [the first example](record/examples.json), change `"sound": true` to `"sound": false` and run the replay again. The report stays on the map at 5 seconds and the high note never plays. The [tests](tests/test_withdrawal.py) check that withdrawal overrides previous choices.

The 24-second film is a pre-rendered, AI-assisted illustration with synthesised tones. Its fictional scene includes no participant responses or field observations.

## Which site would you visit first?

![Berlin study area. Satellite image, predicted allotments in red, OpenStreetMap boundaries in black and total uncertainty in blue.](figs/allotments.png)

In the middle panel find the red patch inside the black outline between the two ponds on the left. Compare it with the larger red patch to its right. Red means a predicted allotment. Black outlines come from OpenStreetMap. Darker blue means more total uncertainty.

In the 26 June 2026 image, the larger patch looks less uncertain and sits outside the mapped outlines. A visit could reveal an outdated boundary, a model error or a change in land use. Neither map establishes whether anyone grows food there.

## What runs today

I built this prototype using one Sentinel-2 scene of central Berlin from 26 June 2026, ESA WorldCover 2021 and OpenStreetMap. With ten labelled pixels for each of six classes, self-training improved mean allotment F1 from 0.359 to 0.404 in ten paired draws. Each draw improved. The test measures agreement with held-out mapped outlines. Cultivation requires a separate local check.

## What the maps measure

In this Berlin window, 160,840 of 177,731 cells inside the reference outlines have a WorldCover tree label (90.5%). WorldCover describes land cover in 2021. The OpenStreetMap outlines describe land use in December 2026. The dates differ, and a tree and a garden can share a place. When I build the training labels, allotments take priority over tree cover. The proposed observatory would let the two layers coexist.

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

The Berlin map and its sample data use the first self-trained draw at ten examples per class, 60 labelled pixels in total. This draw scored 0.302 F1. Across 1,267,000 scored cells, the model predicted 39,451 garden cells inside the outlines and 147,003 outside. It missed 35,454 inside. Just 41,030 of the outside predictions (28%) exceeded 0.5 total uncertainty. Reviewing the high-uncertainty locations alone would skip most of these mismatches.

All ten draws use one fixed geographical split. They show how much the choice of examples matters. Transfer to other seasons and cities remains untested.

### WorldCover agreement outside the outlines

The [run file](results/results.json) reports agreement on five WorldCover classes outside the outlines. It excludes 1,630 cells with no selected base label. Each entry gives the mean and sample standard deviation across the same ten draws.

| Pixels per class | Examples alone | Self-training | Paired gain | Draws improved |
|---|---|---|---|---|
| 5 | 0.627 ± 0.055 | 0.658 ± 0.068 | +0.031 ± 0.022 | 9 of 10 |
| 10 | 0.649 ± 0.049 | 0.685 ± 0.049 | +0.036 ± 0.016 | 10 of 10 |
| 25 | 0.710 ± 0.038 | 0.743 ± 0.040 | +0.033 ± 0.008 | 10 of 10 |

## What changes on a coarser grid

![WorldCover tree cells before and after aggregation with reclassified cells highlighted in orange](figs/resolution-gap.png)

The simulation gives each 3 by 3 group the most frequent WorldCover class. The lower code wins ties. Of 11,983 connected tree patches, 60% are smaller in area than one 30 m cell. About 1,483 hectares of cells originally labelled trees change class. That is the gross area reclassified away from trees. Other cells gain the tree label. The figures here use `resolution_gap_worldcover` in the results file. The separate `resolution_gap` calculation repeats the exercise on model predictions.

## How the model works

The Sentinel-2 L2A scene `S2C_33UUU_20260626_0_L2A` covers central Berlin on 26 June 2026. The window spans 13.25–13.55° E and 52.44–52.58° N, resampled to 1,602 by 2,070 cells. The scene classification masks cloud, shadow, cirrus, saturation and empty cells. The [reference data](reference/) supply the garden class, which takes precedence over WorldCover trees, grass, crops, built land and water.

Ten logistic regressions use spectral bands, vegetation, water and built-up indices, and neighbourhood statistics. Each model resamples the labelled pool. Both methods use a pool of 20,000 training cells to scale the features. For self-training, each model adds its predictions above median confidence, weighted by 0.3 times confidence. This tests a simple idea from [CW-BASS](https://github.com/psychofict/CW-BASS). The deep segmentation architectures of CW-BASS and [FARCLUSS](https://github.com/psychofict/FARCLUSS) remain separate research.

The split alternates 1.6 km blocks. Labelled and scored cells are buffered ten pixels inside their blocks. The unlabelled pool uses the full training blocks. Neighbourhood features can share context near boundaries, and a garden may span blocks. The test cannot establish transfer to independent sites.

## Who decides what appears?

The [record format](record/contribution-0.2.schema.json) distinguishes measurements, interpretations, local accounts and speculation. Each record carries a source, review status and separate choices for map display, exact location, music and model training. The [three examples](record/examples.json) are fictional.

The local replay suppresses pending, disputed and withdrawn reports. It does not delete past downloads, change models already trained or operate a live service. The proposed Berlin pilot would ask residents to decide how to review challenges and when two accounts should stay visible together.

## Proposed fellowship work

The proposal for the Mozilla Fellowship with LAS Art Foundation starts with a question for a Berlin allotment group. Could a dated local account change which site they would check first? The group could choose a better question, appoint reviewers and decide which observations may be shared.

The [proposed listening test](study/Listening-test.md) compares the same 24-second film with and without audio. If sound increases the share of viewers who infer cultivation stopped, the cue needs revision. For a second test in Bulawayo, Ngonidzashe Mpofu's team at the National University of Science and Technology will build ground sensors for sites residents choose.

## Reproduce the Berlin analysis

Use Python 3.12. The optional scan requires FFmpeg with H.264 and AAC. The included December 2026 allotment extract fixes the reference boundaries. Fetching the imagery requires internet access.

```sh
python -m pip install -r requirements.txt
mkdir -p data out figs
python src/fetch.py data
python src/observe.py data out
python src/figures.py data out figs
python -m unittest discover -s tests
```

The model script creates 60 scored runs and one full map in `out/`. To compare with later boundaries, use `python src/fetch.py data-new --refresh` and a separate output directory. A failed refresh stops before writing a new dataset.

The optional [scan](src/listen.py) converts [44 model outputs](figs/berlin.csv) into a diagnostic video. Here a bell marks a point inside a mapped outline. Pitch shifts encode disagreement between models. This diagnostic uses a different sound mapping from One Note Stops.

```sh
python src/listen.py data out out
```

## Attribution

The [Apache 2.0 licence](LICENSE) covers the code. The Berlin figures, scan and tables use the following sources.

Contains modified Copernicus Sentinel data (2026), obtained through Element 84 Earth Search. ESA WorldCover 2021 v200 © ESA WorldCover project 2021 contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Allotment outlines © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [the extract and selection rules](reference/README.md).
