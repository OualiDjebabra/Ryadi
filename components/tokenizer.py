import re
import sentencepiece as spm
from pathlib import Path


class SentencePieceTrainer:

    def __init__(
        self,
        input_file="C:/Users/ADM/Desktop/Ryadi/sub-models and components/rawText.txt",
        cleaned_file="tokenizer_corpus.txt",
        model_prefix="math_tokenizer",
        vocab_size=5000
    ):

        self.input_file = Path(input_file)
        self.cleaned_file = Path(cleaned_file)
        self.model_prefix = model_prefix
        self.vocab_size = vocab_size

    def clean_dataset(self):

        with open(
            self.input_file,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

        # Remove dataset tags
        text = re.sub(
            r"</?(context|q|endOfExercise)>",
            "",
            text,
            flags=re.IGNORECASE
        )

        # Remove extra empty lines
        text = re.sub(
            r"\n\s*\n+",
            "\n",
            text
        )

        with open(
            self.cleaned_file,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(text)

        print("Dataset cleaned.")

    def train(self):

        self.clean_dataset()

        spm.SentencePieceTrainer.train(

            input=str(self.cleaned_file),

            model_prefix=self.model_prefix,

            vocab_size=self.vocab_size,

            model_type="bpe",

            character_coverage=1.0,

            split_digits=False,

            split_by_whitespace=True,

            unk_piece="<unk>",

            bos_piece="<s>",

            eos_piece="</s>",

            pad_piece="<pad>",

            user_defined_symbols=[
                "<latex>",
                "</latex>"
            ]
        )

        print("Tokenizer trained successfully.")

        print(f"Model : {self.model_prefix}.model")
        print(f"Vocab : {self.model_prefix}.vocab")


if __name__ == "__main__":

    trainer = SentencePieceTrainer(
        input_file="../dataset/arabic-math-corpus.txt",
        cleaned_file="../dataset/tokenizer_corpus.txt",
        model_prefix="math_tokenizer",
        vocab_size=8000
    )

    trainer.train()
