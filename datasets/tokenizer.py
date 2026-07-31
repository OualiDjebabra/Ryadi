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

    

    with open(dummy_corpus_path, "w", encoding="utf-8") as f:
        f.write("""<context>نعتبر الدّالة العددية $g$ المعرّفة على $\mathbb{R}$ كما يلي :

$$
g(x)=x^{3}+6 x+12
$$ 

<q>(1) ادرس اتجاه تغير الدالة $g$\\
<q>(2) بيّن أنّ المعادلة $g(x)=0$ تقبل حلّا وحيدا $\alpha$ حيث : $1,48 \prec \alpha \prec-1,47$\\
ثمّ استنتج حسب قيم $x$ إشارة $g(x)$\\
<context>نعتبر الذّالة العددية $f$ المعرّفة على $\mathbb{R}$ بـــا

$$
f(x)=\frac{x^{3}-6}{x^{2}+2}
$$

ليكن $\left(C_{f}\right)$ المنحنى الممثّل لها في مستوٍ منسوب إلى معلم متعامد و متجانس $(o, \vec{i}, \vec{j})$\\

<q>$. \lim _{x \rightarrow+\infty} f(x), \lim _{x \rightarrow-\infty} f(x)$ أحسب $(l$\\
<q>ب) بيّن أنّمه من أجل كل عدد حقيقي $f^{\prime}(x)=\frac{x g(x)}{\left(x^{2}+2\right)^{2}}: x$\\
<q>ج ادرس اتّ جاه تغيّر الذّالة $f$ ثمّ شكّل جدول تغيّر اتها.\\
<q>أ ()$^{\text {بيّن أنّ المستقيم }(\Delta) \text { ذي المعادلة } y=x \text { مقارب مائل لـ }\left(C_{f}\right) \text { عند كل من }-\infty-\infty ~}$\\
<q>ب) ادرس وضعيّة $\left(C_{f}\right)$ بالنّسبة إلى $(\Delta)$.\\
<q>.3 بيّن أنّ : $f(\alpha)=\frac{3}{2} \alpha$ استنتج حصرا للعدد $f(\alpha)$.\\
<q>4. ارسم كلّا من $\left(C_{f}\right)$ و\\
<q>5 . ناقش بيانيا وحسب قيم الوسيط الحقيقي $m$ عدد وإشارة حلول المعادلة : $f(x)=m$
<endOfExercise>
<context>
لتكن الدالة \(g\) المعرفة على \(\mathbb{R}\) كما يلي:

$$
g(x)=(x-1)e^x-1
$$

<q>
احسب نهايات الدالة \(g\) عند أطراف مجموعة التعريف.

<q>
ادرس اتجاه تغير الدالة \(g\)، ثم شكل جدول تغيراتها.

<q>
أثبت أن المعادلة

$$
g(x)=0
$$

تقبل حلاً وحيدًا \(\alpha\) حيث:

$$
1.2 \le \alpha \le 1.3
$$

<q>
استنتج حسب قيم \(x\) إشارة \(g(x)\) على \(\mathbb{R}\).

<context>
نعرف الدالة \(f\) على \(\mathbb{R}\) بـ:

$$
f(x)=\frac{-2x}{\left(e^x-1\right)}
$$

وليكن \((C_f)\) منحناها البياني في المستوى المنسوب إلى معلم متعامد ومتجانس \((O,\vec{i},\vec{j})\).

<q>
احسب نهايات الدالة \(f\) عند حدود مجموعة التعريف.

<q>
أثبت أنه من أجل كل عدد حقيقي \(x \in \mathbb{R}\):

$$
f'(x)=\frac{-2g(x)}{\left(e^x-1\right)^2}
$$

<q>
استنتج اتجاه تغير الدالة \(f\)، ثم شكل جدول تغيراتها.

<q>
أثبت أن المنحنى \((C_f)\) يقبل مستقيمين مقاربين، أحدهما المستقيم \((\Delta)\) ذو المعادلة:

$$
y=2x
$$

<q>
ادرس الوضع النسبي للمنحنى \((C_f)\) بالنسبة إلى المستقيم \((\Delta)\).

<q>
أثبت أن:

$$
f(\alpha)=2(\alpha-1)
$$

ثم استنتج حصرًا لـ \(f(\alpha)\).

<q>
ارسم المنحنى \((C_f)\) والمستقيم \((\Delta)\).

<q>
ناقش بيانياً، حسب قيم الوسيط الحقيقي \(m\)، عدد وإشارة حلول المعادلة:

$$
2x\left(\frac{1}{e^x+1}-1\right)=m
$$

<endOfExercise>


""")

    # Step 1: Train the Tokenizer (Generates dzair_ryadi_tokenizer.model)
    MODEL_PREFIX = "dzair_ryadi_tokenizer"
    train_arabic_math_tokenizer(
        corpus_filepath=dummy_corpus_path,
        model_prefix=MODEL_PREFIX,
        vocab_size=1147
    )

    # Step 2: Test on In-Domain & Unseen OOV Text
    test_queries = [
        "المعادلة: س^2 + ص^2 = 25",             # Regular Arabic Math
        "احسب قيمة f(x) عندما x = 3",            # Arabic + Math
        # Contains unseen emoji/symbols (OOV Test)
        "تكامل 🚀 ∇"
    ]

    process_dataset(f"{MODEL_PREFIX}.model", test_queries)
