import json

merges_path = "/teamspace/lightning_storage/Mytokens/results/merges.json"
vocab_path = "/teamspace/lightning_storage/Mytokens/results/vocab.json"

with open(vocab_path, "r", encoding="utf-8") as f:
    vocab = json.load(f)

with open(merges_path, "r", encoding="utf-8") as f:
    merges = json.load(f)

print(len(vocab))
print(len(merges))

# first 5 merges created
print("First 5 merges :")
print([left + right for left, right in merges[:5]])

print("Last 5 merges :")
print([left + right for left, right in merges[-5:]])

print("The longest tokens in the vocabulary:")
longest = sorted(vocab.values(), key=len, reverse=True)[:1]
print(longest)