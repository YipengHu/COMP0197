# Labs 2026-27

Bring a charged laptop and its charger. Each lab builds on the lectures before it. A few terms come up before the lecture that teaches them in full, and are explained in one line here. Long training runs happen at home.

| Date | Lab | Uses | In this repository |
|---|---|---|---|
| Tue 19 Jan | [Lab 1](#lab-1-set-up-and-a-first-sorter): set up, and a first sorter | Lectures 1 and 2 | [Set-up page](setup.md), [recycling sorter](../examples/recycling) |
| Tue 26 Jan | [Lab 2](#lab-2-make-a-dataset): make a dataset | Lecture 3 | [Make your own dataset](../examples/recycling#make-your-own-dataset) |
| Tue 2 Feb | [Lab 3](#lab-3-plan-a-long-training-run): plan a long training run | Lecture 4 | [Train for longer](../examples/recycling#train-for-longer) |
| Tue 9 Feb | [Lab 4](#lab-4-make-it-useful): make it useful | Lecture 5 | [Answer from written rules](../examples/recycling#answer-from-written-rules), [phone page](../examples/recycling#make-it-an-app) |
| 15 to 19 Feb | Reading week: a long X-ray run, and a kitchen trial | Lecture 6 | [Chest X-ray triage](../examples/chest_xray#train-for-longer) |
| Tue 23 Feb | [Lab 5](#lab-5-read-the-results-and-repair-a-sorter): read the results, and repair a sorter | Lecture 6 | Run logs; the sorter to repair is handed out in the lab |
| Tue 2 Mar | [Lab 6](#lab-6-break-it): break it | Lectures 5 and 7 | [Swap template](../examples/recycling/swap_template.md), [compare with a language model](../examples/recycling#compare-with-a-language-model) |

## Lab 1: set up, and a first sorter
**Before:** start the installation at home if you can, because the downloads take time.

1. Follow the [set-up page](setup.md), and keep your laptop card.
2. Train and test the sorter: `python train.py`, then `python evaluate.py`.
3. Open it on a phone with `python app.py --share`, and try five real objects.

`evaluate.py` prints a 95% confidence interval. Lecture 6 explains how it is made. For now, read it as the likely range if we had used other photos of the same kind. The sorter also starts from a pretrained network: one that has already learned from over a million everyday photos. Lecture 4 covers these.

**At home:** photograph 30 household items, with no people, addresses or documents. Form groups of eight by lab 2.

## Lab 2: make a dataset
1. Prepare your photos with `prepare_photos.py`.
2. Write a labelling guide of at most five rules, then label the same photos as your partner, without looking at each other's answers.
3. Let the sorter label them too, and compare time and agreement with `compare_labels.py`.
4. Choose a route: by hand, machine suggests and a person confirms, or machine labels and a person checks a sample.
5. Write a short dataset record: who collected the photos, the labelling rule, the checks, permission to use them, and known gaps.

## Lab 3: plan a long training run
1. Pilot with a few labels: `python train_long.py --name pilot --start frozen --per-class 20 --epochs 2`. Repeat with `pretrained` and `scratch`, and a new name each time.
2. Time three networks: `python ../check_laptop.py --network resnet50`.
3. Turn that into hours, choose one plan for each laptop, and write your estimate into the command with `--planned-hours 3`.
4. Start it, stop it with Ctrl+C, and check that it carries on.

**At home:** let the run finish, with the laptop plugged in and awake. Also [install the language model](setup.md#6-install-the-language-model-before-lab-4), a 1.9 GB download.

## Lab 4: make it useful
1. Add your long run to the class table: planned hours, actual hours and score, from `outputs/run_log.csv`.
2. Write ten questions about the bins, two of which the rules cannot answer.
3. Run `assistant.py` on them, then swap with your partner pair and attack each other's: a false rule, a hidden instruction, a question with no answer.
4. Add `--check`, and run the same ten questions again. What does it catch, and what does it miss?
5. Make the phone page with `export_phone.py --unsure-below 0.6`. Below this decision threshold, the page says "not sure". Lecture 7 shows how to choose the number.

**In reading week:** let one or two people use the page for a day. Count right bins, wrong bins and "not sure". Also run the X-ray plan from Lecture 6.

## Lab 5: read the results, and repair a sorter
1. Add your X-ray run to the class table. The score is the AUC: how often an X-ray with a finding scores above one without. 0.5 is random order and 1.0 is perfect. Lecture 7 covers it fully.
2. Which plans were worth their hours?
3. Repair the sorter that is handed out, and log each idea and test.

## Lab 6: break it
**The day before:** share your model and a filled-in [swap template](../examples/recycling/swap_template.md) with your partner pair.

1. Photograph difficult but real cases for their sorter: poor light, clutter, odd angles.
2. Give the same photos to the language model with `compare_with_llm.py`. It takes about half a minute for each photo, so use 20 photos or fewer.
3. Test their claim with `evaluate.py --photos`: accuracy with its 95% confidence interval, and recall and precision for general waste.
4. Report the three worst failures. Swap back, and answer each one: fix it, limit the use, or accept it.
