# makes a web page that runs the sorter inside a phone's browser: python export_phone.py --name baseline

import argparse
import json
import shutil

import numpy as np
import onnxruntime
import torch

from data import BINS, CLASSES, HERE, PLACE, load_split
from network import MEAN, STD, batches, load_network


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in training')
    parser.add_argument('--unsure-below', type=float, default=0.0,
                        help='say "not sure" when the largest probability is below this, e.g. 0.6')
    args = parser.parse_args()

    output_path = HERE / 'outputs' / args.name / 'phone'
    output_path.mkdir(parents=True, exist_ok=True)
    model_file = output_path / 'sorter.onnx'

    ## convert the model to ONNX, a format that browsers can run
    net = load_network(HERE / 'outputs' / args.name / 'model.pt')
    with_probs = torch.nn.Sequential(net, torch.nn.Softmax(dim=1)).eval()
    torch.onnx.export(with_probs, (torch.zeros(1, 3, 224, 224),), str(model_file), input_names=['photo'],
                      output_names=['probs'], external_data=False, dynamo=True)

    ## check that nothing was lost
    session = onnxruntime.InferenceSession(str(model_file))
    paths = [path for path, _ in load_split('val')[::10]]
    images = torch.cat(list(batches(paths)))
    before = with_probs(images).detach().numpy()
    after = np.concatenate([session.run(None, {'photo': image[None].numpy()})[0] for image in images])
    same = (before.argmax(1) == after.argmax(1)).sum()
    print(f'Same answer as the original on {same} of {len(paths)} photos')

    ## the page and its settings
    settings = {'classes': CLASSES, 'place': PLACE, 'bins': BINS,
                'mean': MEAN, 'std': STD, 'unsure_below': args.unsure_below}
    with open(output_path / 'settings.json', 'w') as f:
        json.dump(settings, f, indent=2)
    shutil.copy(HERE / 'phone_page.html', output_path / 'index.html')
    print(f'Page saved in {output_path} ({model_file.stat().st_size / 1e6:.1f} MB model)')
    print(f'Try it here first:  python -m http.server 8000 --directory "{output_path}"')
    print('Then open http://localhost:8000')
