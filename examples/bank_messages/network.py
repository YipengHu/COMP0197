# two message classifiers: word counts with one linear layer, and a pretrained Transformer with a new output layer

import numpy as np
import torch
import torch.nn as nn


PRETRAINED = 'HuggingFaceTB/SmolLM2-135M-Instruct'  # 135 million weights, 269 MB, Apache 2.0 licence


class WordCounts(nn.Module):
    # TF-IDF features, then one linear layer
    def __init__(self, vocabulary, idf, num_classes):
        super().__init__()
        from sklearn.feature_extraction.text import TfidfVectorizer
        # words and pairs of words; words that are rare in the training messages count for more
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, vocabulary=vocabulary, dtype=np.float32)
        self.vectorizer.idf_ = idf
        self.classifier = nn.Linear(len(vocabulary), num_classes)

    def forward(self, texts):
        return self.classifier(torch.from_numpy(self.vectorizer.transform(texts).toarray()))


class Transformer(nn.Module):
    # the mean of the token vectors, then one linear layer
    def __init__(self, num_classes, source=PRETRAINED, pretrained=True):
        super().__init__()
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.tokenizer.padding_side = 'right'
        if pretrained:
            self.body = AutoModel.from_pretrained(source, dtype=torch.float32)
        else:
            self.body = AutoModel.from_config(AutoConfig.from_pretrained(source, dtype=torch.float32))
        self.classifier = nn.Linear(self.body.config.hidden_size, num_classes)

    def forward(self, texts):
        tokens = self.tokenizer(list(texts), return_tensors='pt', padding=True, truncation=True, max_length=64)
        tokens = tokens.to(self.classifier.weight.device)
        h = self.body(**tokens).last_hidden_state  # messages x tokens x vector
        mask = tokens['attention_mask'][..., None]  # 0 where a short message was padded
        return self.classifier((h * mask).sum(1) / mask.sum(1))


def save_network(net, classes, model_file, source=None):
    saved = {'classes': classes, 'source': source, 'weights': net.state_dict()}
    if isinstance(net, WordCounts):
        saved['vocabulary'] = {word: int(i) for word, i in net.vectorizer.vocabulary_.items()}
        saved['idf'] = torch.tensor(net.vectorizer.idf_)
    torch.save(saved, model_file)


def load_network(model_file):
    # returns the network and the names of its classes
    saved = torch.load(model_file, weights_only=True, map_location='cpu')
    if 'vocabulary' in saved:
        net = WordCounts(saved['vocabulary'], saved['idf'].numpy(), len(saved['classes']))
    else:
        net = Transformer(len(saved['classes']), saved['source'], pretrained=False)
    net.load_state_dict(saved['weights'])
    return net.eval(), saved['classes']


@torch.no_grad()
def predict(net, texts, batch_size=64):
    # returns one row of class probabilities for each message
    net.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together, for speed
    probs = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        for i, p in zip(idx, net([texts[i] for i in idx]).softmax(dim=1).cpu()):
            probs[i] = p
    return torch.stack(probs)
