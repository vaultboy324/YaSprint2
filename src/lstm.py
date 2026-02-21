import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, pad_token_id):
        super(LSTMModel, self).__init__()   

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

        for name, param in self.lstm.named_parameters():
            if 'bias' in name:
                nn.init.zeros_(param)

                hidden_dim = param.size(0) // 4
                param.data[hidden_dim: 2 * hidden_dim].fill_(1.0)
            else:
                nn.init.xavier_uniform_(param)
            
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        out = self.dropout(lstm_out)
        out = self.fc(out)
        return out
