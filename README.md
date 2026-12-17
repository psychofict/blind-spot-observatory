# Blind Spot Observatory

A satellite map of Berlin that shows where it is unsure, shows what its sensor cannot see, and learns a category the global maps leave out from ten examples.

This is the first working piece of the Blind Spot Observatory, a project by Ebenezer Tarubinga proposed for the Mozilla Fellowship 2027–2028 with LAS Art Foundation. It runs on one Sentinel-2 scene of central Berlin from 26 June 2026 and uses open data only. Every number on this page was measured by the code in this repository. Where a result depends on which training examples were drawn, it is the mean and standard deviation over 10 random draws.

![True colour, the map from ten examples, model doubt and mixed-pixel doubt](figs/overview.png)

## What it shows

Berlin has 1,777 ha of allotment gardens (Kleingärten) inside this 21 by 16 km window: small fenced plots with fruit trees, vegetable beds and sheds. ESA WorldCover, a widely used 10 m global land-cover map, has no class for them. It records 90.5% of their area as tree cover, 5.8% as built-up land and 3.6% as grassland. Anyone who plans green space, heat or biodiversity from that map sees tree cover where people grow food.

The prototype makes three of a map's blind spots visible.

1. Two kinds of doubt for every pixel. Ten models each make their own map. Where they disagree, the map lacks examples or evidence: that is model doubt (blue in the figure above), and more examples reduce it. Where every model hesitates between the same few categories, the pixel looks like several things at once, such as a tree crown over a roof: that is mixed-pixel doubt (orange), and it reflects the pixel rather than a shortage of examples. In the full map, 21.9% of pixels have total doubt above 0.5 on a scale from 0 to 1. Mixed-pixel doubt (mean 0.214) is larger than model doubt (mean 0.081), so most of this map's doubt comes from pixels that look like several things, not from disagreement between the models.

2. A new category from a few examples. Given 10 labelled pixels for each of six categories, WorldCover's five classes in this window plus allotment gardens, the map learns all six. It is scored only on held-out parts of the city it never saw.

3. What the sensor cannot resolve. In WorldCover's own 10 m map of this window, 60% of the 11,983 tree patches are smaller than one 30 m pixel, the grid of the Landsat satellites. Redrawn on a 30 m grid, 1,483 ha of the 14,900 ha of tree cover (10%) disappears. A map should draw that loss as a gap, not as empty land.

![A held-out block: allotment gardens found from ten examples, the OpenStreetMap outlines, and total doubt](figs/allotments.png)

![Tree cover at 10 m, the same trees on a 30 m grid, and what is lost](figs/resolution-gap.png)

## Results

Allotment gardens, scored as F1 (0 to 1, higher is better) on the held-out blocks against OpenStreetMap outlines. Each cell is the mean and standard deviation over 10 random draws of the examples.

| Examples per category | Examples only | With self-training | Gain from self-training | Draws where it helped |
|---|---|---|---|---|
| 5 | 0.314 ± 0.102 | 0.327 ± 0.137 | +0.013 ± 0.048 | 6 of 10 |
| 10 | 0.359 ± 0.065 | 0.404 ± 0.079 | +0.046 ± 0.031 | 10 of 10 |
| 25 | 0.406 ± 0.064 | 0.459 ± 0.086 | +0.053 ± 0.028 | 10 of 10 |

The gains are paired: the same draw of examples with and without self-training. With 10 or more examples per category, self-training helped in every draw. With 5 it did not help reliably.

Agreement with WorldCover on the five classes it shares (trees, grass, crops, built-up, water), on the same held-out blocks:

| Examples per category | Examples only | With self-training | Gain | Draws where it helped |
|---|---|---|---|---|
| 5 | 0.626 ± 0.055 | 0.657 ± 0.068 | +0.031 ± 0.022 | 9 of 10 |
| 10 | 0.648 ± 0.049 | 0.684 ± 0.049 | +0.036 ± 0.016 | 10 of 10 |
| 25 | 0.709 ± 0.038 | 0.742 ± 0.040 | +0.033 ± 0.008 | 10 of 10 |

![Allotment F1 by number of examples, with and without self-training](figs/examples-f1.png)

The full numbers for every run are in `results/results.json`.

## How it works

Data. One Sentinel-2 Level-2A scene (`S2C_33UUU_20260626_0_L2A`) read from Element 84's Earth Search catalogue, cropped to 13.25–13.55° E, 52.44–52.58° N and resampled to a 10 m grid of 1,602 by 2,070 pixels. Cloud, cloud shadow, cirrus, saturated and empty pixels are masked with the scene's own classification layer. Labels come from ESA WorldCover 2021 for trees, grass, crops, built-up land and water, and from the 684 OpenStreetMap polygons tagged `landuse=allotments` for allotment gardens, which take precedence over WorldCover where they overlap.

Features. The ten Sentinel-2 bands, three indices (vegetation, water and built-up), and the local mean and spread of four of them over neighbourhoods of about 50 m and 130 m, so the models can see texture such as the grid of small plots.

Models. An ensemble of ten logistic regression models. Each is trained on a bootstrap resample of the k labelled pixels per category. With self-training, each model then labels 20,000 unlabelled pixels, keeps the more confident half, and is trained again with those pixels added, each weighted by 0.3 times the model's confidence in it. This follows the confidence weighting of CW-BASS (IJCNN 2025).

Doubt. Total doubt is the entropy of the ensemble's averaged prediction. Mixed-pixel doubt is the average entropy of each model's own prediction. Model doubt is the difference between the two, which measures how much the models disagree. All three are divided by the entropy of six equally likely categories, so they run from 0 to 1.

Evaluation. The scene is cut into 1.6 km blocks in a checkerboard. Labelled examples and unlabelled pixels come only from one colour; scores come only from the other. Labelled examples and scored pixels both stay at least 100 m inside their blocks, so they are at least 200 m apart, more than the combined 120 m reach of the texture features.

## Contribution records

A map that admits doubt needs a way for people to add what they know. `record/contribution-0.1.schema.json` is the first draft of the record format. Each contribution states what kind of knowledge it is:

- measurement: read from an instrument or counted
- interpretation: a reading of data or imagery
- local knowledge: known from living or working in the place
- speculation: a question or a possibility

It also records who made it and how they know, which map layers it refers to, who reviewed it, its licence, and whether the contributor has withdrawn it. A withdrawn record leaves every map view. `record/examples.json` holds three invented examples that show the format. They are not real people or claims.

## Limits of this first test

- One scene, one date, one city. Bulawayo and other seasons come next.
- The labels are imperfect. OpenStreetMap allotment outlines include paths, sheds and club houses, and WorldCover 2021 is itself a model's output, five years older than the scene. Agreement with WorldCover is agreement, not accuracy.
- The 30 m map is simulated by a majority vote over 3 by 3 blocks of WorldCover, not read from Landsat.
- The models are deliberately simple, so the doubt layers are easy to read and the whole run works on a laptop. The fellowship moves to the deep few-label segmentation methods of FARCLUSS and CW-BASS.
- The map overcalls allotment gardens. In the draw shown in the figures (F1 0.30, below the mean of 0.40), it marks about 2.5 times as many held-out pixels as the outlines contain, and 92% of the extra pixels are tree cover in WorldCover: parks and woods. Only 28% of those wrong pixels have doubt above 0.5, so the doubt layers miss most of the confident mistakes. People who know the place catch those, which is what the contribution records are for.

## What the fellowship adds

The plan for the twelve-month fellowship with LAS Art Foundation is to turn this prototype into a public observatory for Berlin and Bulawayo. It will add Landsat and low-cost air-quality sensor layers, each showing its resolution and the doubt of each reading. In Bulawayo, Ngonidzashe Mpofu, an electronic engineering student at the National University of Science and Technology (NUST), will build and place the sensors and check the map on the ground. People will get tools to mark a blind spot and to teach the map a new category, such as a seasonal wetland, from a few examples. Review rules for each kind of knowledge will be agreed with the artists, ecologists and residents who contribute. The record format will reach version 1.0 with an open dataset of contributions, and a sound piece made from the observatory's own uncertainty will be presented in Berlin.

## Run it

Python 3.12. The data folder takes about 150 MB.

```
pip install -r requirements.txt
mkdir -p data out figs
python src/fetch.py data
python src/observe.py data out
python src/figures.py data out figs
```

`fetch.py` downloads the scene, WorldCover and the OpenStreetMap outlines. `observe.py` runs the 60 scored runs and the full map and writes `out/results.json` and `out/maps.npz`; it took 4 minutes on a desktop PC, and a second run gave identical results. `figures.py` draws the four figures.

## Related work

- FARCLUSS (Neural Networks): training that keeps the pixels a model is unsure about and rebalances rare classes. https://github.com/psychofict/FARCLUSS
- CW-BASS (IJCNN 2025): confidence-weighted, boundary-aware learning from few labels. https://github.com/psychofict/CW-BASS

## Data and licences

- Contains modified Copernicus Sentinel data [2026], read through Element 84's Earth Search.
- ESA WorldCover 2021 v200, © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium. Licensed under CC BY 4.0.
- Allotment garden outlines © OpenStreetMap contributors, available under the Open Database Licence.

The code is released under the Apache License 2.0 (see `LICENSE`). The figures are derived from the data above and carry the same attributions.
