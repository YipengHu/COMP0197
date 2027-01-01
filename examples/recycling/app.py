# opens the sorter as a web page, to try on this laptop or on a phone

import argparse

import gradio as gr

from data import BINS, CLASSES, HERE, PLACE
from network import load_network, predict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in training')
    parser.add_argument('--share', action='store_true', help='make a public link that works on a phone')
    args = parser.parse_args()

    net = load_network(HERE / 'outputs' / args.name / 'model.pt')

    def sort(photo):
        if photo is None:
            return '', None
        probs = predict(net, [photo])[0].tolist()
        best = CLASSES[probs.index(max(probs))]
        return f'# Bin: {BINS[best]}', dict(zip(CLASSES, probs))

    with gr.Blocks(title='Which bin does this go in?', analytics_enabled=False) as page:
        gr.Markdown(f'# Which bin does this go in?\nTake or choose a photo of one household item. Bins: {PLACE}.')
        photo = gr.Image(type='filepath', sources=['upload', 'webcam'], label='Photo')
        answer = gr.Markdown()
        details = gr.Label(label='What the model thinks it is')
        photo.change(sort, photo, [answer, details])
    page.launch(share=args.share)
