import os
import sentencepiece as spm

# ==========================================
# 1. TRAIN THE CUSTOM SENTENCEPIECE TOKENIZER
# ==========================================


def train_arabic_math_tokenizer(
    corpus_filepath: str,
    model_prefix: str = "dzair_ryadi_tokenizer",
    vocab_size: int = 416
):
    """
    Trains a SentencePiece BPE tokenizer optimized for Arabic & Math.
    - 1:1 Character Parity (character_coverage=1.0)
    - Zero <UNK>s via Byte Fallback (byte_fallback=True)
    - Lightweight Vocabulary (vocab_size=5000)
    """
    print(
        f"Training tokenizer on '{corpus_filepath}' with vocab size {vocab_size}...")

    spm.SentencePieceTrainer.train(
        input=corpus_filepath,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type='bpe',

        # --- CORE PARITY & ZERO-OOV SETTINGS ---
        # Ensures 100% of corpus chars start as 1-token base units
        character_coverage=1.0,
        # Unseen characters decompose to raw bytes (NO <UNK>s)
        byte_fallback=True,

        # --- DOMAIN OPTIMIZATIONS ---
        split_digits=True,              # Keeps individual digits separate for math clarity
        allow_whitespace_only_pieces=True,
        normalization_rule_name='nfkc',  # Cleans up variable Unicode math symbols

        # --- SPECIAL TOKENS ---
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece='<PAD>',
        unk_piece='<UNK>',
        bos_piece='<BOS>',
        eos_piece='<EOS>'
    )
    print(f"✅ Tokenizer trained successfully! Saved as '{model_prefix}.model'")


# ==========================================
# 2. TOKENIZE YOUR DATASET
# ==========================================
def process_dataset(model_path: str, text_samples: list[str]):
    """
    Loads the trained model and encodes text into IDs and string tokens.
    """
    # Load the trained model file
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)

    print("\n" + "="*50)
    print("TOKENIZATION RESULTS")
    print("="*50)

    for idx, text in enumerate(text_samples, 1):
        # Encode to numerical IDs (what your LLM reads)
        token_ids = sp.encode(text, out_type=int)

        # Encode to string pieces (to inspect how text is split)
        token_pieces = sp.encode(text, out_type=str)

        print(f"\n[Sample {idx}]: {text}")
        print(f"  ├─ Token IDs ({len(token_ids)} tokens): {token_ids}")
        print(f"  └─ Subword Pieces: {token_pieces}")

    # Verify decoding (reconstructing original text)
    sample_ids = sp.encode(text_samples[0], out_type=int)
    decoded_text = sp.decode(sample_ids)
    print(f"\n[Reconstruction Check]: '{decoded_text}'")


# ==========================================
# 3. RUNNING THE SCRIPT
# ==========================================
if __name__ == "__main__":
    # Create a dummy corpus file for demonstration
    dummy_corpus_path = "arabic_math_corpus.txt"

    sample_training_data = [
        "المعادلة الأولى هي: س^2 + 5 = 12",
        "احسب تكامل f(x) بالنسبة لـ x.",
        "الدالة التربيعية ص = أ س^2 + ب س + ج",
        "إذا كان س > 0 فإن x + y = 10"
    ]

    with open(dummy_corpus_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sample_training_data))

    # Step 1: Train the Tokenizer (Generates dzair_ryadi_tokenizer.model)
    MODEL_PREFIX = "dzair_ryadi_tokenizer"
    train_arabic_math_tokenizer(
        corpus_filepath=dummy_corpus_path,
        model_prefix=MODEL_PREFIX,
        vocab_size=416
    )

    # Step 2: Test on In-Domain & Unseen OOV Text
    test_queries = [
        "المعادلة: س^2 + ص^2 = 25",             # Regular Arabic Math
        "احسب قيمة f(x) عندما x = 3",            # Arabic + Math
        # Contains unseen emoji/symbols (OOV Test)
        "تكامل 🚀 ∇"
    ]

    process_dataset(f"{MODEL_PREFIX}.model", test_queries)
