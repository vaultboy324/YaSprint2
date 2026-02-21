import re
import ast

from transformers import AutoTokenizer
import pandas as pd
import emoji

DATA_PATH = 'data'
TXT_FILE_NAME = 'tweets.txt'
RAW_DATA_FILE_NAME = 'raw_dataset.csv'
PREPROCESSED_DATA_FILE_NAME = 'preprocessed_dataset.csv'

BASE_TOKENIZER = 'bert-base-uncased'

class DataPreprocessor:
    _data_path = None
    _file_name = None
    _raw_data_file_name = None
    _preprocessed_data_file_name = None

    _tokenizer = None

    def __init__(
            self, 
            data_path=DATA_PATH,
            file_name=TXT_FILE_NAME, 
            raw_data_file_name=RAW_DATA_FILE_NAME,
            preprocessed_data_file_name=PREPROCESSED_DATA_FILE_NAME,
            tokenizer_name=BASE_TOKENIZER,
        ):
        self._data_path = data_path
        self._file_name = file_name
        self._raw_data_file_name = raw_data_file_name
        self._preprocessed_data_file_name = preprocessed_data_file_name

        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def _txt_to_csv(self):
        with open(f'{self._data_path}/{self._file_name}', 'r', encoding='utf-8') as file:
            data = file.read().splitlines()
        
            data = pd.DataFrame(data, columns=['text'])
            data.to_csv(f'{self._data_path}/{self._raw_data_file_name}', index=False)

    @staticmethod
    def __clean_text(series: pd.Series):
        cleaned = series.astype(str).str.lower()
        cleaned = cleaned.str.replace(r'https?://\S+|www\.\S+', '', regex=True)
        cleaned = cleaned.str.replace(r'@\w+', '', regex=True)
        cleaned = cleaned.str.replace(r'[^а-яa-z0-9\s.,!?-]', '', regex=True)
        cleaned = cleaned.str.replace(r'\s+', ' ', regex=True).str.strip()
        return cleaned
    
    def _preprocess_texts(self):
        data = pd.read_csv(f'{self._data_path}/{self._raw_data_file_name}')

        data['text'] = data['text'].fillna('').astype(str)

        data['text'] = self.__clean_text(data['text'])
        data['text'] = data['text'].apply(lambda text: emoji.replace_emoji(text, replace=''))

        data = data[data['text'].str.len() > 0].reset_index(drop=True)

        data = data[data['text'].apply(lambda x: isinstance(x, str) and len(x.strip()) > 0)]

        data.to_csv(f'{self._data_path}/{self._preprocessed_data_file_name}', index=False)

    def _tokenize_texts(self):
        data = pd.read_csv(f'{self._data_path}/{self._preprocessed_data_file_name}')

        texts = data['text'].tolist()   

        # texts = [str(t) if t is not None else '' for t in texts]
        # texts = [t for t in texts if isinstance(t, str) and len(t) > 0]

        tokenizer_data = self._tokenizer(
            texts,
            truncation=True,
            padding=False,
            add_special_tokens=False,
        )
        data['input_ids'] = tokenizer_data['input_ids']
        data.to_csv(f'{self._data_path}/{self._preprocessed_data_file_name}', index=False)

    def get_preprocessed_data(self):
        self._txt_to_csv()
        self._preprocess_texts()
        self._tokenize_texts()

        data = pd.read_csv(f'{self._data_path}/{self._preprocessed_data_file_name}')
        data['input_ids'] = data['input_ids'].apply(ast.literal_eval)
        return data
    
    def get_tokenizer(self):
        return self._tokenizer

