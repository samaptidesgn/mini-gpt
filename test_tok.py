from tokenizer import BPE

tok = BPE()
tok.train('the cat sat on the mat. the cat ate the rat. ' * 50, vocab_size=270)

for i in range(256, 270):
    print(i, repr(tok.vocab[i].decode()))

ids = tok.encode('the cat mat')
print(ids, repr(tok.decode(ids)))