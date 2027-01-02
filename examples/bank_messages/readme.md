# What does this customer need?

"My card was swallowed by the cash machine!" A bank gets thousands of messages like this every day. Somebody has to read each one and pass it to the right team. In this example, a model reads the message and picks one of 77 types of request.

It is one of the two coursework topics. The other is the [recycling sorter](../recycling), and the steps are the same.

## The problem in examples
The model learns from short messages that customers typed, each with one label:

| Message | Request type |
|---|---|
| I am still waiting on my card? | card arrival |
| There is a repeat charge for the same item | transaction charged twice |
| Can I reset my PIN if it is blocked? | PIN blocked |

Some types are easy to tell apart. Others are close: is "my transfer is pending too long" a *pending transfer*, or a *balance not updated after bank transfer*? **Two careful people would not always agree.** To see all 77 types with an example of each, run `python data.py`.

## How the model decides
The baseline does not understand language. It counts the words and pairs of words in the message, and gives more weight to words that are rare (this is called TF-IDF). One linear layer then turns those numbers into a probability for each type.

<img src="../../docs/media/bank_predictions.png" alt="Three messages with the most probable request types and their predicted probabilities" width="800"/>

- **The swallowed card** is what we hope for.
- **The contactless message** is a real request in everyday words. The word "tapping" never appears in the training messages, so the model guesses from what is left.
- **The passport question** fits none of the 77 types, but the model has to pick one.

## Run it
Follow the [set-up page](../../docs/setup.md) first. No GPU is needed.

``` bash
cd examples/bank_messages
python train.py
python evaluate.py
python predict.py "My card was swallowed by the cash machine!"
python app.py
```

The first run downloads the messages (1 MB). On a four-core processor, training then took about 35 seconds. `app.py` opens the classifier as a web page, and `--share` makes a link that works on a phone.

## What you should see

| On 3,080 test messages | Result |
|---|---|
| Accuracy | 88.4% (95% confidence interval 87.3% to 89.6%) |
| Macro-F1 | 0.885 |
| Wrong answers | 356 |

The model trains on 9,000 messages. Another 1,003 from the training file are held out for validation, so that you can choose settings without looking at the test messages.

Accuracy is the fraction of messages with the right type. Macro-F1 also counts messages wrongly added to a type, and every type counts the same. The confidence interval is the likely range of the score with other messages of the same kind.

`evaluate.py` also prints the weakest types and the pairs that are confused most, and saves these files in `outputs/baseline`:

| File | What it is for |
|---|---|
| `mistakes_banking77_test.csv` | The mistakes, with the highest probability first. Read these first |
| `results_banking77_test.json` | The headline numbers, and the count for every type |
| `predictions_banking77_test.csv` | One line for each message, for comparing two models on the same messages |

## When should a person read it?
The model always picks a type, even for "What is the weather tomorrow?". A decision threshold lets it say "not sure" instead, and leaves the message to a person:

``` bash
python evaluate.py --unsure-below 0.5
```

| Threshold | Messages answered | Accuracy on these | Wrong answers |
|---|---|---|---|
| none | 100% | 88.4% | 356 |
| 0.3 | 93% | 92.0% | 229 |
| 0.5 | 83% | 95.7% | 111 |
| 0.7 | 71% | 97.8% | 47 |

A higher threshold makes fewer mistakes, and more work for people. Are all mistakes equally bad? A stolen card is urgent, and a question about exchange rates is not.

## Test it on your own messages
The test messages come from the same source as the training messages. Would it work on messages from people you know? Put them in a CSV file with two columns:

```
text,label
the cashpoint ate my card,card_swallowed
"Can't find my card, think I dropped it",lost_or_stolen_card
how do i renew my passport,none
```

- **Collect** at least 50 messages, written by you or by volunteers, without real names or account details.
- **Label** each one with one of the 77 types, or `none` if no type fits.
- **Put quotation marks** around a message that contains a comma.

``` bash
python evaluate.py --messages my_messages.csv --unsure-below 0.5
```

Messages labelled `none` are not part of the accuracy. They are counted apart, because the right answer to them is "not sure".

To see how clear your labels are, ask someone else to label the same messages in a copy of the file, without seeing yours:

``` bash
python compare_labels.py my_messages.csv partner.csv
```

If you cannot collect messages, use `message_pack.csv`. It has 60 messages that were written for this module. They did not come from customers, so they say less about real use. Even so, the baseline finds them much harder: 67% accuracy on the 49 messages that fit a type (95% confidence interval 53% to 80%), against 88% on the test messages. **Why might that be?**

## Train for longer
`train_long.py` fine-tunes a small pretrained Transformer, [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), with 135 million weights. The first run downloads it (269 MB).

``` bash
python train_long.py --name my_plan --epochs 3 --planned-hours 0.5
python evaluate.py --name my_plan
```

It saves after every epoch, so you can stop it with Ctrl+C and run the same command again to carry on. `--max-hours 4` stops it before an epoch that would go over the budget. To work out the hours before you commit, read the speed it prints after a minute:

> hours = messages × epochs ÷ messages per second ÷ 3600

| Decision | Option |
|---|---|
| Which weights are trained? | `--start pretrained` trains everything, `frozen` only the output layer |
| How many labels? | `--per-class 20` uses 20 messages of each type |
| How long? | `--epochs 3` |

On a four-core processor, the plan above took 30 minutes. On the same test messages:

| | Word counts | Fine-tuned Transformer |
|---|---|---|
| Accuracy | 88.4% | 92.0% |
| 95% confidence interval | 87.3% to 89.6% | 91.1% to 93.0% |
| Wrong answers | 356 | 245 |
| Accuracy on the 49 messages in `message_pack.csv` that fit a type | 67% | 73% |

That is one run. **Is the gain worth the time, and would a customer notice?**

## Change something
Give each experiment its own name, so that it does not overwrite the baseline:

``` bash
python train.py --name longer --epochs 60
python evaluate.py --name longer
```

Choose between settings with the validation accuracy that training prints, and keep the test messages for the end. Training runs are listed in `outputs/run_log.csv`. A run that crashes is not, so add it by hand.

| To change | Look in |
|---|---|
| The messages, or how they are split | `data.py` |
| The features, or the network | `network.py` |
| How the network is trained | `train.py` and `train_long.py` |
| What counts as a good result | `evaluate.py` |

## Before you trust the numbers
- **Some labels are wrong, or could be argued either way.** Read the mistakes before you blame the model.
- **25 test messages also appear in the training file**, so the test score is slightly too good.
- **The types are unbalanced.** In the training file, one type has 187 messages and another has 35. The test set has 40 of each.
- **It is one bank's app, in English, from before 2020.** New products bring new requests that fit none of the 77 types.

## Data
[BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) by Casanueva et al., [2020](https://arxiv.org/abs/2003.04807): 13,083 messages, CC BY 4.0. SmolLM2 by Hugging Face has the Apache 2.0 licence.
