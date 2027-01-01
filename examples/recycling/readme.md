# Which bin does this go in?

You are standing in a UCL kitchen holding an empty yoghurt pot. Paper, mixed recycling or general waste? In this example, you take a photo and a model picks the bin.

It is the running example for the labs, and the starting point for the individual coursework.

## The problem in pictures
The model learns from photos like these. Each one shows a single item and has one of six labels. The labels are then grouped into three of the [bins on the UCL campus](https://www.ucl.ac.uk/sustainable/news/2025/nov/guide-improving-recycling-rate-using-new-4-stream-bins): blue for paper and card, green for mixed recycling, and black for general waste.

<img src="../../docs/media/recycling_photos.jpg" alt="Sample photos of cardboard, paper, glass, metal, plastic and trash, grouped into UCL's blue, green and black bins" width="800"/>

Some of it looks easy: a brown glass bottle looks like glass. Now compare the envelope with the toothbrush, or the paper cup under "trash" with the paper next to it. **What an item looks like is not always what decides its bin.**

## How the model decides
The model does not know what a bin is. It looks at the photo and shares out 100% between the six item types. We then look up the bin for the item type with the largest share, using a short list of UCL's rules in `data.py`.

<img src="../../docs/media/recycling_predictions.jpg" alt="Three photos with the model's confidence in each item type and the bin it chose" width="800"/>

These three photos show why there is more to a good sorter than one accuracy number:

- **The green bottle** is what we hope for.
- **The milk bottle** is called glass, which is wrong, but it still lands in the right bin. The user would never notice.
- **The food pouch** is the costly kind of mistake. It could spoil a load of recycling, and the model gives no hint of doubt.

## Run it
Follow the [set-up page](../../docs/setup.md) first. No GPU is needed.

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
| Right bin, for UCL's three bins | 92% (95% interval 89% to 95%) |
| General waste put in a recycling bin | 9 of 21 |

The interval shows how much the score could move with a different set of test photos. Small differences between computers are normal.

**The 92% is only for UCL's bins.** In a Camden flat, for example, one recycling bin takes paper, card, glass, metal and plastic. The same model, on the same photos, would be scored like this:

| Right bin | Our model | Everything in one bin, with no model |
|---|---|---|
| UCL campus: three bins | 92% | 55% (all in mixed recycling) |
| Camden flat: two bins | 96% | 94% (all in recycling) |

The Camden score is higher, but there the model adds almost nothing. So always say whose bins a score is for, and what you would get without a model.

**Would you install this in a kitchen?** 92% sounds good, but almost half of the general waste would end up in a recycling bin.

`evaluate.py` also saves these files in `outputs/baseline`:

| File | What it is for |
|---|---|
| `mistakes_trashnet_test.jpg` | The mistakes the model was most confident about. Look at these first |
| `results_trashnet_test.json` | The headline numbers |
| `predictions_trashnet_test.csv` | One line per photo, for comparing two models on the same photos |

## Put it on your phone

``` bash
python app.py --share
```

This prints a link that you can open on your phone for up to 72 hours, while the script keeps running. Point it at five real objects. How many does it get right?

Anyone with the link can use the page, and photos sent to it are stored on your laptop. Press Ctrl+C to close it.

## Make your own dataset
The photos above were all taken on a plain, pale background. Your kitchen has worktops, shadows and clutter. Does the model still work there? To find out, you need photos of your own, and somebody has to label them.

**1. Prepare the photos.** Copy them from your phone into one folder, then make copies for sharing:

``` bash
python prepare_photos.py path/to/phone_photos --code g07a
```

Your code is your group number and your letter in the group, so no names are shared. The copies are smaller, and hidden data such as where each photo was taken is removed. **You still need to look through them:** no people, addresses or documents.

**2. Label them, separately.** Each person labels the same photos without looking at the other's answers. The page times every photo.

``` bash
python label_photos.py data/my_photos --by g07a
```

**3. Let the machine try.** The sorter labels the same photos in seconds:

``` bash
python label_photos.py data/my_photos --by sorter --machine
```

**4. Compare.** How long did it take, how often do you agree, and which photos cause trouble?

``` bash
python compare_labels.py g07a g07b
python compare_labels.py g07a sorter
```

The labels are in `outputs/labels`, one file per person. To compare with a partner, put their file there too.

**5. Settle the labels.** Fill in the `decision` column for the photos you disagree on, then write the labels into the file names:

``` bash
python compare_labels.py g07a g07b --write data/my_photos
```

A finished photo is named `label_code_number.jpg`, for example `glass_g07a_012.jpg`. Until you agree on a label, it stays `unlabelled_g07a_012.jpg`.

**6. Test the model on them:**

``` bash
python evaluate.py --photos data/my_photos
```

This looks in sub-folders too, and skips photos without a label. If you train on some of your photos, test on different ones.

## Train for longer
The quick baseline trains one layer. `train_long.py` trains the whole network, on more photos, for as long as you can afford. **Plan before you start:**

> hours = photos × passes ÷ photos per second ÷ 3600

For example, 5,356 photos, 12 passes and 94 photos per second make about 12 minutes. A larger network such as `resnet50` can be eight times slower.

``` bash
python train_long.py --name my_plan --data trashnet realwaste --epochs 12
python evaluate.py --name my_plan
```

- **It saves after every pass.** Stop it with Ctrl+C, or close the laptop. Run the same command again and it carries on from the last finished pass.
- **It keeps to a budget.** `--max-hours 4` stops before a pass that would go over. The learning rate is planned for the number of passes you ask for, so ask for what you can afford.
- **Keep the laptop awake.** Plug it in and turn off automatic sleep.

| Decision | Option |
|---|---|
| Which network? | `--network mobilenet_v3_small`, `efficientnet_b0` or `resnet50` |
| Start from where? | `--start pretrained` trains everything, `frozen` only the final layer, `scratch` starts from nothing |
| Which photos? | `--data trashnet realwaste`, and `--photos` with a folder of your own |
| How many labels? | `--per-class 20` uses 20 photos of each item type |

With `--photos`, about one person in five is kept for checking the model instead of training it. That shows how it does in a home it has never seen.

[RealWaste](https://github.com/sam-single/realwaste) adds photos from a landfill site, where items are crushed and dirty. It has nine labels and the sorter has six. Three of them, textiles, food and plants, are left out until you decide where they belong in `realwaste.py`.

**Is it worth the time?** On a four-core processor, the plan above took 12 minutes. On the same 379 test photos:

| | Quick baseline | 12-minute plan |
|---|---|---|
| Right item type | 82% | 90% |
| Right bin, for UCL's three bins | 92% | 96% |
| General waste put in a recycling bin | 9 of 21 | 5 of 21 |

That is one run, on photos with plain backgrounds. What would you spend four hours on, and how would you show that it helped in a kitchen?

## Make it an app

``` bash
python export_phone.py --name my_plan --unsure-below 0.6
```

This makes a web page in `outputs/my_plan/phone` that runs the model inside the phone's own browser, so photos never leave the phone. The script prints how to try it on your laptop. To use it on a phone, put the folder on any static web host, such as [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site).

With `--unsure-below 0.6`, the page says "Not sure" when the largest share is below 60%. What is the right number for your user?

## Change something
Give each experiment its own name, so that it does not overwrite the baseline:

``` bash
python train.py --name longer --epochs 60
python evaluate.py --name longer
```

Training runs are listed in `outputs/run_log.csv`, including long runs that you stop. A run that crashes is not, so add it by hand. If you add an option to a training script, add it to `run_log.py` too.

| To change | Look in |
|---|---|
| The photos, the split, or which bin each item goes in | `data.py` |
| The network, or how photos are prepared | `network.py` |
| How the network is trained | `train.py` and `train_long.py` |
| What counts as a good result | `evaluate.py` |

## Before you trust the numbers
- **Some test photos may show an item that is also in the training set.** TrashNet does not say which photos show the same object, so the test score may be too optimistic.
- **The bins are UCL's, and simplified.** UCL also has an orange food bin, but there is no food in the photos. Some rules are finer than our six labels: plastic bags go in UCL's black bin, but the sorter sends all plastic to the green one. For a user who lives elsewhere, look up the local rules and change `PLACE` and `BINS` in `data.py`. You don't need to train again, but you do need to evaluate again.
- **The model always gives an answer.** It has no "not sure", even for a photo of a cat.

## Data
[TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang, 2,527 photos, MIT licence. [RealWaste](https://github.com/sam-single/realwaste) by Sam Single, Saeid Iranmanesh and Raad Raad, 4,752 photos, is downloaded from the authors' GitHub page for long runs that use it. That page gives the licence as CC BY-NC-SA 4.0, while [UCI](https://archive.ics.uci.edu/dataset/908/realwaste) lists the same dataset as CC BY 4.0. The pictures on this page use TrashNet photos; see the [picture credits](../../docs/media/credits.md).
