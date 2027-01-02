# Which X-ray should be read first?

It is Monday morning, and 100 chest X-rays are waiting for one radiologist. About half show something that needs attention, but nobody knows which half. Read them in the order they arrived, and someone seriously ill may wait all day.

In this example, a model scores each X-ray so that the most worrying ones are read first. This is called triage. The steps are the same as in the [recycling sorter](../recycling), but a mistake here can delay someone's care.

**This is for teaching only. It must not be used to make decisions about patients.**

## The problem in pictures
The model sees X-rays like these, at this level of detail: 64 by 64 pixels.

<img src="../../docs/media/chest_xray_images.jpg" alt="Five chest X-rays labelled as no finding, and five labelled with different findings" width="800"/>

Bone, fluid and the heart look pale because they block X-rays. Air in the lungs looks dark. Some findings change the picture a lot, such as the pale area low on one side in the "effusion" image. Others are hard to spot: **can you see the nodule?** Radiologists work with far larger images.

The data has labels for 14 findings. To keep things simple, the model answers one question: does this X-ray show any of them?

## How the model decides
The model gives each X-ray a score between 0 and 1, and the highest scores are read first. If the model were perfect, the two groups below would not overlap at all.

<img src="../../docs/media/chest_xray_scores.png" alt="Scores for X-rays with no finding and X-rays with a finding. The two groups overlap heavily" width="800"/>

They overlap a lot, so wherever we draw the line, called the decision threshold, we pay for it:

- **Move the line right**, and more X-rays with no finding can be set aside, but more findings are missed.
- **Move the line left**, and fewer findings are missed, but the radiologist reads nearly everything.

Here the line is placed to flag 95% of the X-rays with a finding. That is a decision about patients, not about code. Who should make it?

## Run it
Follow the [set-up page](../../docs/setup.md) first. No GPU is needed.

``` bash
cd examples/chest_xray
python train.py
python evaluate.py
```

The first run downloads the X-rays (402 MB). On a four-core processor, training then took just over two minutes and testing took under 30 seconds. Your laptop will differ. To keep it quick, the baseline trains on 20,000 of the 78,468 training X-rays.

For a smaller download (83 MB) and a faster run, use 28-pixel images:

``` bash
python train.py --name small --size 28
python evaluate.py --name small
```

## What you should see

| On 22,433 test X-rays | Result |
|---|---|
| X-rays with a finding that are in the 20% read first | 31% (20% in random order) |
| X-rays with no finding that are set aside, with the line drawn as above | 16% |
| X-rays with a finding that are still missed | 510 of 10,505 |
| AUC: how often an X-ray with a finding scores above one without | 0.71 (0.5 is random order, 1.0 is perfect) |

Back to Monday morning. Of the first 20 X-rays read, about 14 would show a finding, compared with about 9 in random order. That is some help, but the model is nowhere near good enough to use. Deciding that, and explaining why, is the point of the example.

## Train for longer
This is the long run for reading week. With a few hours of laptop time, you could use larger images, a larger network or more epochs. You cannot afford all three. **Which would help a radiologist most?**

``` bash
python train_long.py --name my_plan --network resnet18 --size 64 --epochs 5 --planned-hours 0.5
python evaluate.py --name my_plan
```

It saves after every epoch, so you can stop it with Ctrl+C and run the same command again to carry on. `--max-hours 4` stops it before an epoch that would go over the budget.

| Decision | Options | What it costs |
|---|---|---|
| Image size | `--size 28`, `64`, `128` or `224` | Twice the size takes about four times as long. Downloads are 83 MB, 402 MB, 1.4 GB and 3.9 GB, and need up to three times that much disk space |
| Network | `--network small`, `resnet18` or `densenet121` | Larger networks are slower |
| Training X-rays | `--num-train 20000`, or all 78,468 | Time grows in step |
| Epochs | `--epochs 5` | Time grows in step |

Try a plan with `--num-train 2000 --epochs 1` first. It prints how long the epoch took, so you can work out the hours before you commit to them.

On a four-core processor, the plan above took 31 minutes. On the same test X-rays:

| | Quick baseline | 31-minute plan |
|---|---|---|
| AUC | 0.71 | 0.76 |
| X-rays with a finding that are in the 20% read first | 31% | 33% |
| X-rays with no finding that are set aside, when aiming to flag 95% of X-rays with a finding | 16% | 23% |
| X-rays with a finding that are still missed | 510 | 474 |

That is one run. It is better, but would you now use it?

## Questions to ask
- **What does a miss cost?** Run `python evaluate.py --target 0.99`. How many X-rays with no finding can still be set aside?
- **Who is missed?** Compare the findings in the last table that `evaluate.py` prints. An average can hide a serious weakness.
- **Is accuracy useful here?** What would a model that says "no finding" for every X-ray score?
- **Would you use it?** What evidence would you want first, and from which hospital?

## Before you trust the numbers
- **The labels contain errors.** They were extracted from written reports by software, and a [radiologist's review](https://arxiv.org/pdf/1907.12720) found many to be wrong. This includes the labels in the pictures above.
- **A model can learn the wrong thing.** The same review found that most of the pneumothorax cases already had a chest drain, so a model could detect the treatment instead of the disease.
- **The images are tiny.** At 64 pixels, small findings such as nodules may not be visible at all.
- **You cannot check for repeated patients.** This version has no patient identifiers. The [original NIH files](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) have them.
- **It is one source.** A good score here says little about another hospital.

## Data
[ChestMNIST](https://zenodo.org/records/10519652), from MedMNIST v2 by Yang et al., CC BY 4.0. It is a small-image version of ChestX-ray14 from the NIH Clinical Center (Wang et al., 2017), with 112,120 X-rays. The pictures on this page use ChestMNIST images; see the [picture credits](../../docs/media/credits.md).
