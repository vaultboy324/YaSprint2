import torch
from torch.utils.data import Dataset

class TokenizedTextDataset(Dataset):
    def __init__(self, tokenized_texts, tokenizer, seq_length=20):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.vocab_size = tokenizer.vocab_size
        self.pad_token_id = self.tokenizer.pad_token_id

        self.inputs = []
        self.targets = []

        for text_tokens in tokenized_texts:
            if len(text_tokens) < seq_length + 1:
                padded = text_tokens + [self.pad_token_id] * (seq_length + 1 - len(text_tokens))
                self.inputs.append(padded[:seq_length])
                self.targets.append(padded[1:seq_length + 1])
            else:
                for i in range(0, len(text_tokens) - seq_length):
                    self.inputs.append(text_tokens[i:i + seq_length])
                    self.targets.append(text_tokens[i + 1:i + seq_length + 1])
    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return torch.tensor(self.inputs[idx], dtype=torch.long), torch.tensor(self.targets[idx], dtype=torch.long)
