# Set up your laptop

Do this before the first lab if you can. It takes about half an hour, most of it waiting for downloads. You need about 10 GB of free disk space, and no GPU.

## 1. Create the environment
Install [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) first. On Windows, use the [Windows Subsystem for Linux](https://learn.microsoft.com/en-us/windows/wsl/install). Then, in a terminal:

``` bash
micromamba create --name comp0197 python=3.12 git -y
micromamba activate comp0197
```

## 2. Get the code

``` bash
git clone https://github.com/YipengHu/COMP0197.git
cd COMP0197
```

## 3. Install the packages

``` bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r examples/requirements.txt
```

If your laptop has an NVIDIA GPU, use `pip install torch torchvision` for the first line instead. On a Mac, either version can use the Apple GPU.

## 4. Check it, and make your laptop card

``` bash
python examples/check_laptop.py
```

This names anything that is missing. If all is well, it trains a network for 30 seconds and prints your laptop card, such as:

```
System           Linux x86_64
Processor cores  4
Memory           17 GB
GPU              none
Free disk space  53 GB
Network          mobilenet_v3_small
Training speed   94 photos per second
```

**Keep this card.** The training speed tells you how much you can train in an evening, and you will need it to plan your long runs. Try a larger network too, with `--network efficientnet_b0` or `--network resnet50`.

## 5. Train your first model

``` bash
cd examples/recycling
python train.py
python evaluate.py
python app.py
```

The first command also downloads the photos and the pretrained network. The last one prints a link that opens your sorter in a browser. Now go to the [recycling example](../examples/recycling).

## 6. Install the language model, before lab 4
Labs 4 and 6 use [Qwen3-VL](https://ollama.com/library/qwen3-vl:2b-instruct), a small language model that takes text and photos. It runs on your own laptop with [Ollama](https://ollama.com), and nothing you ask it leaves the laptop. It needs 1.9 GB of disk space and about 4 GB of free memory.

``` bash
micromamba install --name comp0197 -c conda-forge ollama -y
ollama serve
```

Leave that running. In a second terminal:

``` bash
micromamba activate comp0197
ollama pull qwen3-vl:2b-instruct
cd examples/recycling
python assistant.py "Which bin for a coffee cup?"
```

On a four-core processor without a GPU, an answer took 3 to 7 seconds, and a photo took about 30. If your laptop cannot run it, share your partner's.

## If something goes wrong

| Problem | Try this |
|---|---|
| `command not found: python`, or packages are missing | Run `micromamba activate comp0197` in this terminal |
| A download stops halfway | Run the same command again |
| `Cannot reach Ollama` | Run `ollama serve` in another terminal, and leave it running |
| The speed is much lower than a friend's | Plug the laptop in, close other programs and test again |
| Nothing works, and the lab is starting | Share a neighbour's laptop today, and ask for help before the next lab |
