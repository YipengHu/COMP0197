# the run log: one line in outputs/run_log.csv for each training run

import csv
from datetime import datetime

from data import HERE


LOG_FILE = HERE / 'outputs' / 'run_log.csv'
COLUMNS = ['time', 'name', 'status', 'network', 'start', 'data', 'photos', 'epochs', 'lr', 'seed',
           'val_accuracy', 'planned_hours', 'hours']


def log_run(**values):
    values['time'] = datetime.now().isoformat(timespec='seconds')
    values['val_accuracy'] = round(values['val_accuracy'], 4)
    values['hours'] = round(values['hours'], 3)
    LOG_FILE.parent.mkdir(exist_ok=True)
    is_new = not LOG_FILE.exists()
    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(values)


def trained_on(name):
    # the data of every logged run with this name, e.g. {'trashnet+realwaste'}
    if not LOG_FILE.exists():
        return set()
    with open(LOG_FILE, newline='') as f:
        return {row['data'] for row in csv.DictReader(f) if row['name'] == name}
