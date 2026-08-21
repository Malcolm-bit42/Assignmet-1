import numpy as np
from tokenizer import ByteBPETokenizer, save_vocab, save_merges, END_OF_TEXT, train_bpe
from dataset import iter_documents
import time

VOCAB_SIZE = 4000
SPECIAL_TOKENS = [END_OF_TEXT]

VAL_TEXT_PATH = "/teamspace/lightning_storage/Mytokens/TinyStoriesV2-GPT4-valid.txt"
train_text_path = "/teamspace/lightning_storage/Mytokens/TinyStoriesV2-GPT4-train.txt"

TEST_PARAGRAPH_COUNT = 2000
VOCAB_OUT_PATH = "vocab_2.json"
MERGES_OUT_PATH = "merges_2.json"

validation_tokens = "validation_tokens_2.npy"
test_tokens = "test_tokens_2.npy"

# --- Train split: we need ALL the data, but stream it in via iter_documents
# instead of a raw f.read(), so we never hold two full copies (raw text +
# split list) in memory at once, and document boundaries are handled
# consistently with how iter_documents defines them.
print("Streaming train documents...")
train_docs = list(iter_documents(train_text_path, END_OF_TEXT))
print("total train paragraphs:", len(train_docs))
train_text = END_OF_TEXT.join(train_docs) + END_OF_TEXT

print("Training BPE tokenizer at vocab_size =", VOCAB_SIZE)
vocab, merges, compression_ratio = train_bpe(train_text, VOCAB_SIZE, SPECIAL_TOKENS)
print("Trained vocab size:", len(vocab), "compression ratio:", compression_ratio)
save_vocab(vocab, VOCAB_OUT_PATH)
save_merges(merges, MERGES_OUT_PATH)

tokenizer = ByteBPETokenizer(vocab, merges, SPECIAL_TOKENS)

# Encoding the training set
"""
print("Encoding train split...")
train_ids = tokenizer.encode(train_text)

train_ids = np.array(train_ids, dtype=np.uint16)
assert train_ids.max() < VOCAB_SIZE, "train tokens exceed vocab size"
train_ids.tofile(TRAIN_TOKENS_OUT_PATH)"""

# --- Val split: deterministic split, last TEST_PARAGRAPH_COUNT docs go to test.
print("Streaming val documents...")
val_docs = list(iter_documents(VAL_TEXT_PATH, END_OF_TEXT))
print("total paragraphs in val text:", len(val_docs))
assert len(val_docs) > TEST_PARAGRAPH_COUNT, "not enough paragraphs to split off a test set"

new_val_docs = val_docs[:-TEST_PARAGRAPH_COUNT]
test_docs = val_docs[-TEST_PARAGRAPH_COUNT:]

print("new val paragraphs:", len(new_val_docs))
print("test paragraphs:", len(test_docs))

new_val_text = END_OF_TEXT.join(new_val_docs) + END_OF_TEXT
test_text = END_OF_TEXT.join(test_docs) + END_OF_TEXT

print("Encoding val split...")
start = time.time()
new_val_ids = np.array(tokenizer.encode(new_val_text), dtype=np.uint16)
final_time = time.time() - start
print(f"Total validation data encoding time: {final_time:.2f}s")

print("Encoding test split...")
start = time.time()
test_ids = np.array(tokenizer.encode(test_text), dtype=np.uint16)
final = time.time() - start
print(f"Total test data encoding time: {final:.2f}s")

print("new val tokens:", len(new_val_ids), "min =", new_val_ids.min(), "max =", new_val_ids.max())
print("test tokens:", len(test_ids), "min =", test_ids.min(), "max =", test_ids.max())

new_val_ids.tofile(validation_tokens)
test_ids.tofile(test_tokens)