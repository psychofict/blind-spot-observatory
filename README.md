# Blind Spot Observatory

The 2021 WorldCover map shows tree cover in [Berlin](figs/allotments.png). A gardener sees a place to grow food. Can a public map keep both accounts and show who gets to question them?

[Watch the 28-second Berlin study](figs/berlin.mp4) · [Follow the 44 samples](figs/berlin.csv) · [Inspect the results](results/results.json)

At **6 seconds**, the model predicts an allotment. A high bell means the point also lies inside an OpenStreetMap allotment. At **18 seconds**, almost the same note sounds without the bell. The model predicts another garden with little disagreement, but the point lies outside the outlines. Which place would you visit first? What would you ask the gardener?

![A Berlin test block showing satellite imagery, red predictions, black allotment outlines and total uncertainty](figs/allotments.png)

Look between the ponds north of the river in the [26 June 2026 scene](figs/allotments.png). The red patch has no matching outline. A gap in the outlines could mean a mapping omission, a change of use or a model error. A visit could tell those stories apart.

This is a research prototype by Ebenezer Tarubinga, proposed for the Mozilla Fellowship with LAS Art Foundation. The map, listening study and example records run locally. The proposed community observatory requires work with participants.

## Reading the score

The scan samples every other 10 m cell from west to east in a held-out block chosen for its high share of mapped gardens. The route deliberately crosses a disagreement between sources. Each half-second note represents one prediction. Its pitch identifies the class. As the ten models disagree more, two pitches move further apart. Higher bars show the same change. Red marks an allotment prediction. The dark strip under the bars follows the bell.

The audio is synthesised directly from [the map](src/listen.py). It contains no field recordings or testimony. Missing observations would leave a silent step. All 44 samples here have data. The CSV gives each onset, zero-based row and column, class, normalised disagreement and outline membership.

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

The pictures and sound use the first self-trained draw at ten examples per class, 60 labelled pixels in total. Across 1,267,000 scored cells, the model predicted 39,451 garden cells inside the outlines and 147,003 outside. It missed 35,454 inside. Just 41,030 of the outside predictions (28%) exceeded 0.5 total uncertainty. Reviewing just the high-uncertainty locations would skip most of these mismatches.

The [run file](results/results.json) also reports agreement on WorldCover’s five selected classes outside the outlines. The calculation excludes 1,630 test cells with no selected base label. These results measure agreement on one scene. Ten draws describe sensitivity to label selection. Another season or city could give different results.

## What changes on a coarser grid

![WorldCover tree cells before and after aggregation with reclassified cells highlighted in orange](figs/resolution-gap.png)

The simulation gives each 3 by 3 group the most frequent WorldCover class. The lower code wins ties. Of 11,983 connected tree patches, 60% are smaller in area than one 30 m cell. About 1,483 hectares of cells originally labelled trees change class. That is the gross area reclassified away from trees. Other cells gain the tree label. The source is WorldCover throughout.

## How the model works

The Sentinel-2 L2A scene `S2C_33UUU_20260626_0_L2A` covers central Berlin on 26 June 2026. The window spans 13.25–13.55° E and 52.44–52.58° N, resampled to 1,602 by 2,070 cells. The scene classification masks cloud, shadow, cirrus, saturation and empty cells. The [reference data](reference/) supply the garden class, which takes precedence over WorldCover trees, grass, crops, built land and water.

Ten logistic regressions use spectral bands, vegetation, water and built-up indices, and neighbourhood statistics. Each model resamples the labelled pool. It scores 20,000 training cells and, for self-training, adds predictions above its median confidence, weighted by 0.3 times confidence. This tests a simple idea from [CW-BASS](https://github.com/psychofict/CW-BASS). The deep segmentation architectures of CW-BASS and [FARCLUSS](https://github.com/psychofict/FARCLUSS) remain separate research.

The split alternates 1.6 km blocks. Labelled and scored cells are buffered ten pixels inside their blocks. The unlabelled pool uses the full training blocks. Neighbourhood features can share context near boundaries, and a garden may span blocks. The test cannot establish transfer to independent sites.

## A contribution is a decision

The [record examples](record/examples.json) are fictional. They show how a contributor could describe a measurement, interpretation, local account or speculation. The [schema](record/contribution-0.1.schema.json) records the basis, source layers, review and withdrawal. It is a draft format. It does not enforce publication choices.

The proposed Berlin pilot would let gardeners choose the question, restrict locations and keep a disputed interpretation beside the original. A contributor would decide what may be published and under what licence. Withdrawal from the live service cannot recall downloaded copies.

In Bulawayo, a proposed second test would start with a question chosen by residents and interested local students. No organisation, equipment deployment or exhibition is committed.

## Reproduce the study

Use Python 3.12 and FFmpeg with H.264 and AAC for the video. The included December 2026 allotment extract fixes the reference boundaries. Fetching the imagery requires internet access.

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

The [Apache 2.0 licence](LICENSE) covers the code. The figures, scan and tables use the following sources.

Contains modified Copernicus Sentinel data (2026), obtained through Element 84 Earth Search. ESA WorldCover 2021 v200 © ESA WorldCover project 2021 contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Allotment outlines © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [the extract and selection rules](reference/README.md).
