import json
import logging
import pathlib
import torch
from transformers import AutoTokenizer

from tokenizers.processors import BertProcessing
from tokenizers import ByteLevelBPETokenizer, decoders

logging.basicConfig(level=logging.INFO)

def create_tokenizer(return_pretokenized, path, tokenizer_type: str = "word-level", tokenizer_ckpt: str = None):
    
    if return_pretokenized:
        print(f'*******use pretrained tokenizer*****{return_pretokenized}*******')
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_ckpt)
        return tokenizer

    if tokenizer_type == "byte-level":
        return read_byte_level(path)
    elif tokenizer_type == "word-level":
        return read_word_level(path)
    else:
        raise ValueError(f"Invalid tokenizer type: {tokenizer_type}")

def train_bytelevel(
    path,  
    save_path,  
    vocab_size=30522,  
    min_frequency=1, 
    special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>", "<S>", "<O>", "<P>"],  
):
    
    tokenizer = AutoTokenizer.from_pretrained("./my_local_bert")
    tokenizer.train_new_from_iterator(path, vocab_size=vocab_size, min_frequency=min_frequency)
    # tokenizer.add_tokens(special_tokens)
    tokenizer.save_pretrained(save_path)
    vocab = tokenizer.get_vocab()
    with open(f"{save_path}/vocab.json", "w") as vocab_file:
        json.dump(vocab, vocab_file)
    
    print(f"Tokenizer saved to {save_path}")
    print(f"Vocabulary saved to {save_path}/vocab.json")

def read_byte_level(path: str):
    """
    UPDATED: Uses AutoTokenizer to support BERT.
    Original version crashed on BERT because it looked for BPE 'merges.txt'.
    """
    print(f"Loading tokenizer from {path}...")
    tokenizer = AutoTokenizer.from_pretrained("./my_local_bert")
    
    # Add legacy properties required by inference_main.py if they are missing
    if not hasattr(tokenizer, 'vocab_size'):
        tokenizer.vocab_size = tokenizer.vocab_size 
        
    # Ensure __len__ property exists for the dataset length checks
    tokenizer.__len__ = property(lambda self: self.vocab_size)

    print(f"Vocab size: {tokenizer.vocab_size}")
    
    # Test encoding to ensure it works
    test_text = "Bores can be divided into two classes."
    encoded = tokenizer.encode(test_text)
    print(f"Test Encode: {encoded}")
    print(f"Test Decode: {tokenizer.decode(encoded, skip_special_tokens=True)}")

    return tokenizer


def read_word_level(path: str):

    from transformers import PreTrainedTokenizerFast

    logging.info(f"Loading tokenizer from {path}/word-level-vocab.json")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=f"{str(pathlib.Path(path))}/word-level-vocab.json",
        bos_token="[CLS]",
        eos_token="[SEP]",
        unk_token="[UNK]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        mask_token="[MASK]",
        padding_side="right",
    )

    # add length property to tokenizer object
    tokenizer.__len__ = property(lambda self: self.vocab_size)

    return tokenizer


def train_word_level_tokenizer(
    path: str,
    vocab_size: int = 10000,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
):

    from tokenizers import Tokenizer, normalizers, pre_tokenizers
    from tokenizers.models import WordLevel
    from tokenizers.normalizers import NFD, Lowercase, StripAccents
    from tokenizers.pre_tokenizers import Digits, Whitespace
    from tokenizers.processors import TemplateProcessing
    from tokenizers.trainers import WordLevelTrainer

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Sequence([NFD(), Lowercase(), StripAccents()])
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [Digits(individual_digits=True), Whitespace()]
    )
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )

    trainer = WordLevelTrainer(vocab_size=vocab_size, special_tokens=special_tokens)
    tokenizer.train(files=[path], trainer=trainer)

    tokenizer.__len__ = property(lambda self: self.vocab_size)

    tokenizer.enable_truncation(max_length=512)

    print(tokenizer.encode("the red.").ids)

    print(tokenizer.encode("the red."))

    tokenizer.save(f"{str(pathlib.Path(path).parent)}/word-level-vocab.json")


if __name__ == "__main__":
    import sys
    import os

    if sys.argv[1] == "train-word-level":
        train_word_level_tokenizer(path=sys.argv[2])
    elif sys.argv[1] == "train-byte-level":
        path = f"./data/{sys.argv[2]}/"
        data_path = [path + item for item in os.listdir(path) if 'train' in item]
        train_bytelevel(path=data_path, vocab_size=int(sys.argv[3])+5, save_path=path)
    elif sys.argv[1] == "create":
        create_tokenizer(path=sys.argv[2])
