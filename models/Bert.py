import torch
import torch.nn as nn

__all__ = ["Bert"]

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        assert self.head_dim * num_heads == embed_size, "Embed size needs to be divisible by num_heads"

        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out = nn.Linear(num_heads * self.head_dim, embed_size)

    def forward(self, values, keys, query, mask):
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        # Split the embedding into self.num_heads different pieces
        values = values.reshape(N, value_len, self.num_heads, self.head_dim)
        keys = keys.reshape(N, key_len, self.num_heads, self.head_dim)
        queries = query.reshape(N, query_len, self.num_heads, self.head_dim)

        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(queries)

        # Scaled dot-product attention
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        attention = torch.softmax(energy / (self.embed_size ** (1 / 2)), dim=3)

        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(
            N, query_len, self.num_heads * self.head_dim
        )

        out = self.fc_out(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, num_heads, dropout, forward_expansion):
        super(TransformerBlock, self).__init__()
        self.attention = MultiHeadAttention(embed_size, num_heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, value, key, query, mask):
        attention = self.attention(value, key, query, mask)

        # Add skip connection, run through normalization and finally dropout
        x = self.dropout(self.norm1(attention + query))
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward + x))
        return out

class BERT(nn.Module):
    def __init__(
        self, 
        vocab_size, 
        embed_size, 
        num_layers, 
        num_heads, 
        device, 
        forward_expansion, 
        dropout, 
        max_length, 
        pooler_dense_size
    ):
        super(BERT, self).__init__()
        self.embed_size = embed_size
        self.device = device
        self.word_embeddings = nn.Embedding(vocab_size, embed_size)
        self.position_embeddings = nn.Embedding(max_length, embed_size)
        self.segment_embeddings = nn.Embedding(3, embed_size) # Typically 2, but 3 to account for padding
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    embed_size,
                    num_heads,
                    dropout=dropout,
                    forward_expansion=forward_expansion
                )
                for _ in range(num_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.pooler = nn.Sequential(
            nn.Linear(embed_size, pooler_dense_size),
            nn.Tanh()
        )

    def forward(self, x, mask, token_type_ids):
        N, seq_length = x.shape
        position_ids = torch.arange(0, seq_length).unsqueeze(0).repeat(N, 1).to(self.device)
        out = self.dropout(
            self.word_embeddings(x) + self.position_embeddings(position_ids) + self.segment_embeddings(token_type_ids)
        )

        # In BERT, the same Transformer block is applied several times.
        for layer in self.layers:
            out = layer(out, out, out, mask)

        # Apply the pooler to the first token of the sequence
        first_token_tensor = out[:, 0]
        pooled_output = self.pooler(first_token_tensor)

        return out, pooled_output

class BERTModel(nn.Module):
    def __init__(self, vocab_size, embed_size=768, num_layers=12, num_heads=12, forward_expansion=4, dropout=0.1, max_length=512, pooler_dense_size=768):
        super(BERTModel, self).__init__()
        self.bert = BERT(vocab_size, embed_size, num_layers, num_heads, "cuda" if torch.cuda.is_available() else "cpu", forward_expansion, dropout, max_length, pooler_dense_size)
        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x):
        batch_size, seq_length = x.size()
        mask = (x != 0).unsqueeze(1).repeat(1, seq_length, 1).unsqueeze(1)  
        mask = mask.cuda(0)  
        token_type_ids = torch.zeros(batch_size, seq_length).long().cuda(0)
        out, _ = self.bert(x, mask, token_type_ids)
        return self.fc(out)

def Bert_base():
    vocab_size = 522
    model = BERTModel(vocab_size)
    return model
