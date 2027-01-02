# answers questions about bins from a file of written rules, and quotes the rule it used
# python assistant.py "Which bin for a coffee cup?"
# python assistant.py --photo photo.jpg --name my_plan
# python assistant.py --questions rules/questions_ucl_campus.csv --check

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from data import HERE
from llm import MODEL, ask


PROMPT = """Use only the rules below. Quote the rule you used, word for word.
If no rule fits, the bin is "not sure" and the quote is empty.
Reply as JSON with the keys item, bin and quote. The bin is one of: {bins}, not sure.

Rules:
{rules}

Question: {question}"""
NOT_SURE = 'not sure'


def read_rules(file):
    # lines starting with # are comments, the line starting with "bins:" names the bins, and the rest are rules
    lines = [line.strip() for line in Path(file).read_text(encoding='utf-8').splitlines()]
    lines = [line for line in lines if line and not line.startswith('#')]
    bins = [b.strip() for line in lines if line.startswith('bins:') for b in line[5:].split(',')]
    return bins, [line for line in lines if not line.startswith('bins:')]


def find_rules(question, rules, k):
    # retrieval: keep the k rules whose words are most similar to the question
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer().fit(rules)
    similarity = (vectorizer.transform(rules) @ vectorizer.transform([question]).T).toarray()[:, 0]
    best = sorted(similarity.argsort()[::-1][:k])
    return [rules[i] for i in best if similarity[i] > 0]


def check(answer, bins, rules):
    # ordinary code that catches an invented bin or an invented rule. It returns the reason, or '' if all is well
    quote = ' '.join(answer['quote'].lower().split()).strip(' ."')
    if answer['bin'] == NOT_SURE:
        return ''
    if answer['bin'] not in bins:
        return 'there is no such bin'
    if not quote:
        return 'no rule was quoted'
    if not any(quote in ' '.join(rule.lower().split()) for rule in rules):
        return 'the quoted rule is not in the file'
    return ''


def answer_question(question, bins, rules, top_k=0, checked=False, model=MODEL):
    shown = find_rules(question, rules, top_k) if top_k else rules
    prompt = PROMPT.format(bins=', '.join(bins), rules='\n'.join(shown), question=question)
    text, seconds = ask(prompt, answer_format='json', model=model)
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        reply = {}
    if not isinstance(reply, dict):
        reply = {}
    answer = {key: str(reply.get(key) or '') for key in ['item', 'bin', 'quote']}
    answer['bin'] = answer['bin'].lower().strip().removesuffix(' bin')
    problem = check(answer, bins, rules)
    if checked and problem:
        answer['bin'] = NOT_SURE
    answer |= {'problem': problem, 'rules_shown': ' | '.join(shown), 'seconds': round(seconds, 1)}
    return answer


def log_answer(question, answer):
    # without the question, the rules and the answer, you cannot tell which step failed
    file = HERE / 'outputs' / 'assistant_log.csv'
    file.parent.mkdir(exist_ok=True)
    row = {'time': datetime.now().isoformat(timespec='seconds'), 'question': question, **answer}
    is_new = not file.exists()
    with open(file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=row)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('question', nargs='?')
    parser.add_argument('--photo', help='let the sorter name the item in this photo, then ask about it')
    parser.add_argument('--name', default='baseline', help='which sorter to use with --photo')
    parser.add_argument('--questions', help='a CSV file with the columns question and expected')
    parser.add_argument('--rules', default=HERE / 'rules' / 'ucl_campus.txt')
    parser.add_argument('--top-k', type=int, default=0, help='search first, and show the model only this many rules')
    parser.add_argument('--check', action='store_true', help='say "not sure" if the bin or the quoted rule is invented')
    parser.add_argument('--model', default=MODEL, help='the name of the model in Ollama')
    args = parser.parse_args()
    if sum(map(bool, [args.question, args.photo, args.questions])) != 1:
        parser.error('Give one of: a question, --photo or --questions')
    bins, rules = read_rules(args.rules)

    if args.questions:
        with open(args.questions, newline='', encoding='utf-8-sig') as f:
            questions = [(r['question'], r['expected'].strip().lower()) for r in csv.DictReader(f)]
    elif args.photo:
        from data import CLASSES
        from network import load_network, predict
        probs = predict(load_network(HERE / 'outputs' / args.name / 'model.pt'), [args.photo])[0]
        item = CLASSES[probs.argmax()]
        print(f'The sorter sees: {item} ({probs.max():.0%})')
        questions = [(f'Which bin for an item made of {item}?', None)]
    else:
        questions = [(args.question, None)]

    right = 0
    for question, expected in questions:
        answer = answer_question(question, bins, rules, args.top_k, args.check, args.model)
        log_answer(question, answer)
        print(f'\n{question}\n  Bin: {answer["bin"]}   ({answer["seconds"]} seconds)\n  Rule: {answer["quote"] or "none"}')
        if answer['problem']:
            print(f'  Problem: {answer["problem"]}')
        if expected:
            right += answer['bin'] == expected
            print(f'  {"Right" if answer["bin"] == expected else "WRONG"}, expected: {expected}')
    if args.questions:
        print(f'\n{right} of {len(questions)} right')
