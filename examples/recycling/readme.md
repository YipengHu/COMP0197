# Which bin does this go in?

You are standing in the kitchen holding an empty yoghurt pot. Paper, mixed recycling or general waste? In this example, you take a photo and a model picks the bin.

It is the running example for the labs, and the starting point for the individual coursework.

## The problem in pictures
The model learns from photos like these. Each one shows a single item and has one of six labels. The labels are then grouped into three bins.

<img src="../../docs/media/recycling_photos.jpg" alt="Sample photos of cardboard, paper, glass, metal, plastic and trash, grouped into three bins" width="800"/>

Some of it looks easy: a brown glass bottle looks like glass. Now compare the envelope with the toothbrush, or the paper cup under "trash" with the paper next to it. **What an item looks like is not always what decides its bin.**

## How the model decides
The model does not know what a bin is. It looks at the photo and shares out 100% between the six item types. We then look up the bin for the item type with the largest share.

<img src="../../docs/media/recycling_predictions.jpg" alt="Three photos with the model's confidence in each item type and the bin it chose" width="800"/>

These three photos show why there is more to a good sorter than one accuracy number:

- **The green bottle** is what we hope for.
- **The milk bottle** is called glass, which is wrong, but it still lands in the right bin. The user would never notice.
- **The food pouch** is the costly kind of mistake. It could spoil a load of recycling, and the model gives no hint of doubt.

## Run it
Use the `comp0197` environment with PyTorch, as described in the [main page](../../README.md). No GPU is needed.

``` bash
cd examples/recycling
python train.py
python evaluate.py
python predict.py path/to/photo.jpg
```

The first run downloads the photos (43 MB) and a small pretrained network (10 MB). On a four-core processor, training then took about 15 seconds and testing took 5. Your laptop will differ.

**Why is it so quick?** The network has already learned to see edges, textures and shapes from over a million everyday photos. We keep all of that fixed, and train only the last layer to connect it to our six item types.

## What you should see

| On 379 test photos | Result |
|---|---|
| Right item type | 82% (95% interval 78% to 85%) |
| Right bin | 92% (95% interval 89% to 95%) |
| General waste put in a recycling bin | 9 of 21 |

The interval shows how much the score could move with a different set of test photos. Small differences between computers are normal.

**Would you install this in a kitchen?** 92% sounds good, but almost half of the general waste would end up in a recycling bin.

`evaluate.py` also saves these files in `outputs/baseline`:

| File | What it is for |
|---|---|
| `mistakes_trashnet_test.jpg` | The mistakes the model was most confident about. Look at these first |
| `results_trashnet_test.json` | The headline numbers |
| `predictions_trashnet_test.csv` | One line per photo, for comparing two models on the same photos |

## Try it on your own photos
The photos above were all taken on a plain, pale background. Your kitchen has worktops, shadows and clutter. Does the model still work there? Sort your photos into folders named after the item types, leaving out any you don't have:

```
my_photos/
    cardboard/  glass/  metal/  paper/  plastic/  trash/
```

``` bash
python evaluate.py --photos path/to/my_photos
```

- Use `.jpg` or `.png` files. iPhones often save `.heic` files, which need converting first.
- Leave out people, addresses and personal documents.
- If you improve the model using some of your photos, test it on different ones.

## Change something
Give each experiment its own name, so that it does not overwrite the baseline:

``` bash
python train.py --name longer --epochs 60
python evaluate.py --name longer
```

Every training run that finishes adds a line to `outputs/run_log.csv`. If you add an option to `train.py`, add it to the log too.

| To change | Look in |
|---|---|
| The photos, the split, or which bin each item goes in | `data.py` |
| The network, or how photos are prepared | `network.py` |
| How the network is trained | `train.py` |
| What counts as a good result | `evaluate.py` |

## Before you trust the numbers
- **Some test photos may show an item that is also in the training set.** TrashNet does not say which photos show the same object, so the test score may be too optimistic.
- **The bins are a simplification.** They follow the [national rules for England](https://www.gov.uk/guidance/simpler-recycling-household-recycling-in-england), where paper and card are normally collected apart from glass, metal and plastic. Councils choose their own containers, so check the local rules.
- **The model always gives an answer.** It has no "not sure", even for a photo of a cat.

## Data
[TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang, 2,527 photos, MIT licence. The pictures on this page use TrashNet photos; see the [picture credits](../../docs/media/credits.md).
