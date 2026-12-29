import json
import os

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

SEP = "<|sep|>"


def _contains_component(config, component_type):
    if isinstance(config, dict):
        if config.get("type") == component_type:
            return True
        return any(_contains_component(value, component_type) for value in config.values())
    if isinstance(config, list):
        return any(_contains_component(value, component_type) for value in config)
    return False


def tokenizer_is_valid(path, expected_vocab=None):
    """Return whether a saved tokenizer is a complete, reversible ByteLevel BPE."""
    try:
        tok = Tokenizer.from_file(path)
        config = json.loads(tok.to_str())
    except Exception:
        return False
    vocab = tok.get_vocab()
    if expected_vocab is not None and tok.get_vocab_size() != expected_vocab:
        return False
    if SEP not in vocab:
        return False
    if not _contains_component(config.get("pre_tokenizer"), "ByteLevel"):
        return False
    if not _contains_component(config.get("decoder"), "ByteLevel"):
        return False
    return set(pre_tokenizers.ByteLevel.alphabet()).issubset(vocab)


def add_missing_bytelevel_decoder(source_path, destination_path=None):
    """Add only the decoder needed by a legacy checkpoint tokenizer.

    The vocabulary and token IDs are preserved, so an old checkpoint remains
    compatible. This does not add missing byte-alphabet entries; new training
    data must use a tokenizer produced by ``train_tokenizer`` instead.
    """
    tok = Tokenizer.from_file(source_path)
    config = json.loads(tok.to_str())
    if not _contains_component(config.get("pre_tokenizer"), "ByteLevel"):
        raise ValueError("legacy tokenizer is not ByteLevel")
    changed = not _contains_component(config.get("decoder"), "ByteLevel")
    if changed:
        tok.decoder = decoders.ByteLevel()
    target = destination_path or source_path
    temporary = target + ".tmp"
    tok.save(temporary)
    os.replace(temporary, target)
    return changed


def train_tokenizer(sample_file, vocab, out_path):
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=[SEP],
        min_frequency=1,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    if hasattr(tok, "train"):
        try:
            tok.train([sample_file], trainer=trainer)
        except TypeError:
            tok.train_on_corpus(open(sample_file, encoding="utf-8").read().split("\n"), trainer=trainer)
    elif hasattr(tok, "train_file"):
        tok.train_file(sample_file, trainer=trainer)
    tok.save(out_path)
    return tok

def load_tokenizer(path):
    return Tokenizer.from_file(path)

def sep_id(tok):
    return tok.get_vocab()[SEP]
