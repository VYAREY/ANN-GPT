from collections import Counter
import json
from tqdm import tqdm

class BPETokenizer:
    def save(self, path):
        data = {
            "vocab": self.vocab,
            "merges": self.merges
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.vocab = data["vocab"]
        self.merges = [tuple(pair) for pair in data["merges"]]


    def train(self, text, vocab_size):
        word_counts = Counter(text.split())

        tokenized_vocab = {}

        for word, count in word_counts.items():
            word_in_tokens = tuple(list(word) + ["</w>"])

            tokenized_vocab[word_in_tokens] = count

        self.merges=[]

        for i in tqdm(range(vocab_size), desc="BPE обучение"):

            best = self.get_best_pair(tokenized_vocab)
            
            if not best:
                break

            self.merges.append(best)
            tokenized_vocab = self.merge_pair(best, tokenized_vocab)

        self.vocab = {"<PAD>": 0, "<UNK>": 1, "</w>": 2, "<user>": 3, "<assistant>": 4}

        for word_tuple in tokenized_vocab:
            for token in word_tuple:
                if token not in self.vocab:
                    self.vocab[token] = len(self.vocab)
            
                
        
    def get_best_pair(self, tokenized_vocab):
        pairs = Counter()
        
        for word_tuple, frequency in tokenized_vocab.items():
            for i in range(len(word_tuple) - 1):
                pair = (word_tuple[i], word_tuple[i+1])
                pairs[pair] += frequency
                
        if not pairs:
            return None

        return pairs.most_common(1)[0][0]
    
    def merge_pair(self, best_pair, tokenized_vocab):
        new_vocab = {}
        
        for word_tuple, frequency in tokenized_vocab.items():
            new_word = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i+1]) == best_pair:
                    new_word.append(word_tuple[i] + word_tuple[i+1])
                    i += 2
                else:
                    new_word.append(word_tuple[i])
                    i += 1
            
            new_vocab[tuple(new_word)] = frequency
            
        return new_vocab
    
    def encode(self, text):
        words = text.split()
        all_tokens = []
        
        for word in tqdm(words, desc="Кодирую текст"):
            word_tokens = list(word) + ["</w>"]
            
            for merge in self.merges:
                i = 0
                new_tokens = []
                while i < len(word_tokens):
                    if i < len(word_tokens) - 1 and (word_tokens[i], word_tokens[i+1]) == merge:
                        new_tokens.append(word_tokens[i] + word_tokens[i+1])
                        i += 2
                    else:
                        new_tokens.append(word_tokens[i])
                        i += 1
                word_tokens = new_tokens
            
            all_tokens.extend(word_tokens)
        
        ids = [self.vocab.get(token, self.vocab["<UNK>"]) for token in all_tokens]
        return ids
    
    def decode(self, ids):
        inverse_vocab = {number: token for token, number in self.vocab.items()}
        dcd=[]
        for i in ids:
            dcd.append(inverse_vocab.get(i, "<UNK>"))

        dcd_result="".join(dcd).replace("</w>", " ").strip()
        return dcd_result








