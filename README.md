# COMP0197: Applied Deep Learning
[UCL Module](https://www.ucl.ac.uk/module-catalogue/modules/applied-deep-learning-COMP0197) | [CS](https://www.ucl.ac.uk/computer-science/) | [UCL Moodle Page]()
>Term 2, Academic Year 2026-27 

## 1. Development environment
The worked examples and the coursework starting code use Python and PyTorch. The older tutorials offer an option between TensorFlow and PyTorch. The [development environment](docs/dev.md) document contains details of the supported development environment, though it is not mandatory.  


## 2. Worked examples
Three real problems run through the lectures. All of them run on a laptop without a GPU. Each has a quick baseline, and longer training runs that need planning. The [lab page](docs/labs.md) shows what each lab uses.

| Example | Question | Used for |
|---|---|---|
| [Recycling sorter](examples/recycling) | Which bin does this go in? | Labs, and one of two coursework topics |
| [Bank messages](examples/bank_messages) | What does this customer need? | The other coursework topic |
| [Chest X-ray triage](examples/chest_xray) | Which X-ray should be read first? | Lectures, and a long run in reading week |

### Quick start
The [set-up page](docs/setup.md) has every step, a script that checks your laptop, and help if something goes wrong. In short, create a micromamba environment `comp0197` and install PyTorch:
``` bash
micromamba create --name comp0197 python=3.12 -y 
micromamba activate comp0197 
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu 
pip install -r examples/requirements.txt
```

Train and test the recycling sorter:
``` bash
cd examples/recycling
python train.py
python evaluate.py
```


## 3. Legacy tutorials
These tutorials are from previous years. They are kept for reference and are not needed for the 2026-27 labs or coursework.

Some of them use TensorFlow, which needs one more package:
``` bash
pip install tensorflow-cpu 
```

Go to a tutorial folder and run the training script:
``` bash
cd path/to/tutorial
python train_pt.py
# or
python train_tf.py
```

Notes:
- Each tutorial folder has its own `readme` with any extra dependencies or data.
- `*_pt.py` scripts use PyTorch, `*_tf.py` scripts use TensorFlow 2.
- Visual outputs are saved to files, no GUI required.


### Convolutional neural networks
[Image classification](tutorials/img_cls)  
[Image segmentation](tutorials/img_sgm)

### Recurrent neural networks
[Text classification](tutorials/txt_cls)  
[Character generation](tutorials/char_gen)

### Transformers
[Language modelling](tutorials/gen_tform)

### Variational autoencoder
[MNIST generation](tutorials/mnist_vae)

### Generative adversarial networks
[Face image simulation](tutorials/face_gan)


## 4. Reading list
A collection of books and research papers is provided in the [Reading List](docs/reading.md).


## 5. Acknowledgements
The worked examples use public data from [TrashNet](https://github.com/garythung/trashnet), [RealWaste](https://github.com/sam-single/realwaste), [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) and [MedMNIST](https://medmnist.com/), and the open models [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). AI tools, including Claude, were used to help prepare the code and text of the worked examples.
