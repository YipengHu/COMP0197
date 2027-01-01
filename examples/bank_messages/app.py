# opens the classifier as a web page, to try on this laptop or on a phone

import argparse

import gradio as gr

from data import HERE
from network import load_network, predict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in training')
    parser.add_argument('--unsure-below', type=float, default=0.0, help='say "not sure" below this probability')
    parser.add_argument('--share', action='store_true', help='make a public link that works on a phone')
    args = parser.parse_args()

    net, classes = load_network(HERE / 'outputs' / args.name / 'model.pt')

    def route(message):
        if not message.strip():
            return '', None
        probs = predict(net, [message])[0].tolist()
        best = classes[probs.index(max(probs))].replace('_', ' ')
        title = best if max(probs) >= args.unsure_below else 'not sure, ask a person'
        return f'# {title}', {c.replace('_', ' '): p for c, p in zip(classes, probs)}

    with gr.Blocks(title='What does this customer need?', analytics_enabled=False) as page:
        gr.Markdown('# What does this customer need?\nType a message to a bank. Do not use real names or account numbers.')
        message = gr.Textbox(label='Message', submit_btn=True)
        answer = gr.Markdown()
        details = gr.Label(label='Most probable request types', num_top_classes=5)
        message.submit(route, message, [answer, details])
    page.launch(share=args.share)
