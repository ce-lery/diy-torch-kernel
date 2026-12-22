import sentencepiece as spm


tokenizer = spm.SentencePieceProcessor()
tokenizer.Load("./examples/pretrain/results/tokenizer/spm.model")


# encode: text => is
print(tokenizer.encode_as_pieces("蟋蟀が鳴いている。"))
print(tokenizer.encode_as_ids("蟋蟀が鳴いている。"))

# decode: id => text
# print(sp.decode_pieces(['▁', 'これは', '、', 'テスト', 'です', '。']))
print(tokenizer.decode_ids([236, 163, 143, 236, 163, 132, 268, 3909, 4038, 261]))

print(tokenizer.encode_as_pieces("<s>日本の首都は、"))
print(tokenizer.encode_as_ids("<s>日本の首都は、"))

print(f"Vocab size: {tokenizer.vocab_size()}")
print(f"BOS id: {tokenizer.bos_id()}")
print(f"EOS id: {tokenizer.eos_id()}")
print(f"UNK id: {tokenizer.unk_id()}")
print(f"PAD id: {tokenizer.pad_id()}")

eos_piece = tokenizer.id_to_piece(tokenizer.eos_id())
bos_piece = tokenizer.id_to_piece(tokenizer.bos_id())

print(tokenizer.encode_as_pieces(bos_piece+"日本の首都は、"))
print(tokenizer.encode_as_ids(bos_piece+"日本の首都は、"))
