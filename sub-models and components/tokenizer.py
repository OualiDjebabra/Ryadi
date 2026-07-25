import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",              # One sentence per line
    model_prefix="math_tokenizer",   # Output files
    vocab_size=16000,                # Adjust as needed
    model_type="bpe",                # or "unigram"
    character_coverage=1.0,
    unk_id=0,
    pad_id=1,
    bos_id=2,
    eos_id=3,
)
