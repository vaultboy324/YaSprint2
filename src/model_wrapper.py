import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

class ModelWrapper:
    _model = None

    _train_loader = None
    _val_loader = None
    _test_loader = None

    _epochs = 0
    _lr = 0

    _device = 'cpu'

    _tokenizer = None

    _weight_decay = 0

    def __init__(self, model, train_loader, val_loader, test_loader, epochs, lr, device, tokenizer, weight_decay):
        self._model = model

        self._train_loader = train_loader
        self._val_loader = val_loader
        self._test_loader = test_loader

        self._epochs = epochs
        self._lr = lr

        self._device = device

        self._tokenizer = tokenizer

        self._weight_decay = weight_decay

    def train_model(self):
        self._model.to(self._device)

        criterion = nn.CrossEntropyLoss(ignore_index=self._tokenizer.pad_token_id)
        optimizer = optim.Adam(self._model.parameters(), lr=self._lr, weight_decay=self._weight_decay)

        train_losses = []
        val_losses = []
        best_val_loss = float('inf')

        for epoch in range(self._epochs):
            self._model.train()
            total_train_loss = 0

            train_pbar = tqdm(self._train_loader, desc=f'Epoch {epoch+1}/{self._epochs} [Train]')

            for batch_idx, (inputs, targets) in enumerate(train_pbar):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                optimizer.zero_grad()

                outputs = self._model(inputs)

                loss = criterion(outputs.permute(0, 2, 1), targets)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                optimizer.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(self._train_loader)
            train_losses.append(avg_train_loss)

            self._model.eval()
            total_val_loss = 0

            with torch.no_grad():
                for inputs, targets in self._val_loader:
                    inputs, targets = inputs.to(self._device), targets.to(self._device)
                    outputs = self._model(inputs)
                    loss = criterion(outputs.permute(0, 2, 1), targets)
                    total_val_loss += loss.item()

            avg_val_loss = total_val_loss / len(self._val_loader)
            val_losses.append(avg_val_loss)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(self._model.state_dict(), 'models/best_model.pth')
            
            print(f'Epoch {epoch+1}/{self._epochs}:')
            print(f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
        
        return train_losses, val_losses
    
    def test_model(self):
        self._model.eval()
        criterion = nn.CrossEntropyLoss(ignore_index=self._tokenizer.pad_token_id)
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in self._test_loader:
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                outputs = self._model(inputs)
                
                loss = criterion(outputs.permute(0, 2, 1), targets)
                total_loss += loss.item()

                predicted = outputs.argmax(dim=-1)
                mask = targets != self._tokenizer.pad_token_id
                correct += ((predicted == targets) * mask).sum().item()

                total += mask.sum().item()

            avg_loss = total_loss / len(self._test_loader)
            accuracy = 100 * correct / total

            print(f'  Test Loss: {avg_loss:.4f}')
            print(f'  Test Accuracy: {accuracy:.2f}%')
    
        return avg_loss, accuracy
    
    def generate_text(self, start_text, max_length=20):
        self._model.eval()
        
        input_ids = self._tokenizer.encode(start_text, return_tensors='pt').to(self._device)
        original_length = input_ids.shape[1]

        with torch.no_grad():
            for _ in range(max_length):
                outputs = self._model(input_ids)
                next_token_logits = outputs[:, -1, :]
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
                input_ids = torch.cat([input_ids, next_token], dim=1)

        full_text = self._tokenizer.decode(input_ids[0], skip_special_tokens=True)
        generated_part = self._tokenizer.decode(input_ids[0, original_length:], skip_special_tokens=True)
        return {
            'full': full_text,
            'generated': generated_part
        }
    
    def test_completion(self, proportion=0.75, num_samples=100, min_size=10):
        results = []

        for inputs, _ in self._test_loader:
            for seq in inputs:
                text = self._tokenizer.decode(seq, skip_special_tokens=True)
                words = text.split()

                split = int(len(words) * proportion)
                start = ' '.join(words[:split])
                target = ' '.join(words[split:])

                if len(target) < min_size:
                    continue

                generated_data = self.generate_text(start, max_length=len(words) - split)

                results.append({
                    'start': start,
                    'target': target,
                    'generated': generated_data['generated'],
                    'full': generated_data['full'],
                })
                if len(results) >= num_samples:
                    return results

        return results
    
    def load_from_file(self, model_path='models/best_model.pth'):
        state_dict = torch.load(model_path, map_location=self._device)
        self._model.load_state_dict(state_dict)
        return self._model
