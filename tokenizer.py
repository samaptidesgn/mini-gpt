import re, json
from collections import Counter

PAT = re.compile(r'\s?\w+|\s?[^\w\s]+|\s+')

class BPE:
    def __init__(self, merges=None):
        self.merges = merges or {}
        self.cache = {}
        self._build_vocab()

    def _build_vocab(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), i in self.merges.items():
            self.vocab[i] = self.vocab[a] + self.vocab[b]
        self.vocab_size = 256 + len(self.merges)
        self.eot = self.vocab_size

    @staticmethod
    def _merge(w, pair, new_id):
        out, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and (w[i], w[i + 1]) == pair:
                out.append(new_id); i += 2
            else:
                out.append(w[i]); i += 1
        return tuple(out)

    def train(self, text, vocab_size):
        words = Counter(PAT.findall(text))
        vocab = {tuple(w.encode('utf-8')): c for w, c in words.items()}
        next_id = 256
        while next_id < vocab_size:
            pairs = Counter()
            for w, c in vocab.items():
                for p in zip(w, w[1:]):
                    pairs[p] += c
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            self.merges[best] = next_id
            vocab = {self._merge(w, best, next_id): c for w, c in vocab.items()}
            next_id += 1
        self._build_vocab()

    def encode(self, text):
        ids = []
        for w in PAT.findall(text):
            if w not in self.cache:
                t = tuple(w.encode('utf-8'))
                while len(t) > 1:
                    best = min(zip(t, t[1:]), key=lambda p: self.merges.get(p, float('inf')))
                    if best not in self.merges:
                        break
                    t = self._merge(t, best, self.merges[best])
                self.cache[w] = t
            ids.extend(self.cache[w])
        return ids

    def decode(self, ids):
        return b''.join(self.vocab[i] for i in ids if i in self.vocab).decode('utf-8', errors='replace')

    def save(self, path):
        json.dump([[a, b, i] for (a, b), i in self.merges.items()], open(path, 'w'))

    @classmethod
    def load(cls, path):
        return cls({(a, b): i for a, b, i in json.load(open(path))})