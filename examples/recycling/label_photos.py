# labels a folder of photos, by hand on a web page or by machine, and records how long each photo takes
# by hand:     python label_photos.py data/my_photos --by g07a
# by machine:  python label_photos.py data/my_photos --by sorter --machine

import argparse
import csv
import time

from data import BINS, CLASSES, HERE, find_photos


def photo_id(path):
    # the part of the name that never changes, e.g. g07a_012 in unlabelled_g07a_012.jpg
    return path.stem.split('_', 1)[-1]


def add_row(file, photo, label, seconds):
    is_new = not file.exists()
    with open(file, 'a', newline='') as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(['photo', 'label', 'seconds'])
        writer.writerow([photo, label, round(seconds, 2)])


def read_labels(file):
    with open(file, newline='') as f:
        return {row['photo']: row for row in csv.DictReader(f)}


def label_by_machine(photos, file, name):
    from network import load_network, predict
    net = load_network(HERE / 'outputs' / name / 'model.pt')
    for path in photos:
        start = time.time()
        label = CLASSES[predict(net, [path])[0].argmax()]
        add_row(file, photo_id(path), label, time.time() - start)
    print(f'{len(photos)} photos labelled in {file}')


def label_by_hand(photos, file):
    import gradio as gr

    def show(position):
        # the clock starts when the photo is sent to the page
        if position < len(photos):
            return position, time.time(), str(photos[position]), f'Photo {position + 1} of {len(photos)}'
        return position, time.time(), None, f'All done. Your labels are in {file}'

    def choose(label, position, shown_at):
        if position < len(photos):
            add_row(file, photo_id(photos[position]), label, time.time() - shown_at)
        return show(position + 1)

    with gr.Blocks(title='Label the photos', analytics_enabled=False) as page:
        position, shown_at = gr.State(0), gr.State(0.0)
        title = gr.Markdown()
        photo = gr.Image(height=420, interactive=False, show_label=False, buttons=[])
        with gr.Row():
            buttons = [(c, gr.Button(f'{c} ({BINS[c]})')) for c in CLASSES] + [('unsure', gr.Button('unsure'))]
        outputs = [position, shown_at, photo, title]
        for label, button in buttons:
            button.click(lambda p, t, label=label: choose(label, p, t), [position, shown_at], outputs,
                         concurrency_limit=1)
        page.load(lambda: show(0), None, outputs)
    page.launch(inbrowser=True, allowed_paths=[str(p.parent.resolve()) for p in photos])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', help='folder of photos named like unlabelled_g07a_012.jpg')
    parser.add_argument('--by', required=True, help='who is labelling, e.g. g07a')
    parser.add_argument('--machine', action='store_true', help='let a trained sorter label the photos')
    parser.add_argument('--name', default='baseline', help='which sorter to use with --machine')
    args = parser.parse_args()

    label_path = HERE / 'outputs' / 'labels'
    label_path.mkdir(parents=True, exist_ok=True)
    label_file = label_path / f'{args.by}.csv'
    done = read_labels(label_file) if label_file.exists() else {}
    photos = [p for p in find_photos(args.folder) if photo_id(p) not in done]
    print(f'{len(photos)} photos to label, {len(done)} already done')
    if photos:
        label_by_machine(photos, label_file, args.name) if args.machine else label_by_hand(photos, label_file)
