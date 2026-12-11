import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

vocab = {
    "I": 0,
    "want": 1,
    "to": 2,
    "learn": 3,
    "deep": 4,
    "learning":5
}
sentence = "I want to learn deep learning"

tokens = sentence.split()

token_ids = [vocab[word] for word in tokens]
input_ids = torch.tensor(token_ids)

# print(input_ids)

embedding_layer = nn.Embedding(
    num_embeddings=6,
    embedding_dim=12
)

embeddings = embedding_layer(input_ids)

# print(embeddings)
# print("Shape:", embeddings.shape)



def positional_encoding(seq_len, d_model):
    PE = torch.zeros(seq_len, d_model)
    for pos in range(seq_len):
        for i in range(0, d_model, 2):
            PE[pos, 1] = math.sin(
                pos / (10000 ** (i / d_model))
            )
            PE[pos, i+1] = math.cos(
                pos / (10000 ** (i / d_model))
            )
    return PE
seq_len = 6
d_model = 12

PE = positional_encoding(seq_len, d_model)

# print(PE)
# print("Shape:", PE.shape)


final_embeddings = embeddings + PE

# print(final_embeddings)
# print(final_embeddings.shape)


X = final_embeddings.unsqueeze(0)
# print(X.shape)

d_model = 12

Wq = nn.Linear(d_model, d_model)
Wk = nn.Linear(d_model, d_model)
Wv = nn.Linear(d_model, d_model)

Q = Wq(X)
K = Wk(X)
V = Wv(X)

scores = torch.matmul(Q, K.transpose(-2, -1))

# print(scores)
# print(scores.shape)

d_k = 12

scaled_scores = scores / (math.sqrt(d_k))
# print(scaled_scores)

attention_weights = torch.softmax(
    scaled_scores,
    dim=-1
)

# print(attention_weights)


attention_output = torch.matmul(
    attention_weights,
    V
)

# print(attention_output)
# print(attention_output.shape)

output_values = attention_output[0].detach().cpu().numpy()

fig, ax = plt.subplots(figsize=(10, 5))
heatmap = ax.imshow(output_values, aspect="auto", cmap="coolwarm")
ax.set_xticks(range(output_values.shape[1]))
ax.set_xticklabels(range(output_values.shape[1]))
ax.set_yticks(range(len(tokens)))
ax.set_yticklabels(tokens)
ax.set_xlabel("Output dimension")
ax.set_ylabel("Token")
ax.set_title("Scaled Dot-Product Attention Output")
fig.colorbar(heatmap, ax=ax, label="Value")
fig.tight_layout()
plt.show()
