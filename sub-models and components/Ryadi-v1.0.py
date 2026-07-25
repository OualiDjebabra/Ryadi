import numpy as np
import sentencepiece as spm


class SentencePieceEncoder:

    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)

    def encode(self, text):
        return self.sp.encode(text, out_type=int)

    def encode_tokens(self, text):
        return self.sp.encode(text, out_type=str)

    def decode(self, ids):
        return self.sp.decode(ids)

    @property
    def vocab_size(self):
        return self.sp.get_piece_size()

    def token_to_id(self, token):
        return self.sp.piece_to_id(token)

    def id_to_token(self, idx):
        return self.sp.id_to_piece(idx)


class Model:

    def __init__(self, inputText,
                 modelPath="math_tokenizer.model",
                 numSMTs=400):

        self.inputText = inputText
        self.numSMTs = numSMTs

        self.encoder = SentencePieceEncoder(modelPath)

        self.embeddingMatrix = (
            np.random.randn(
                self.encoder.vocab_size,
                self.numSMTs
            ).astype(np.float32) * 0.01
        )

        self.lastTokenIDs = []

        self.SMTtoID = {}
        self.IDtoSMT = {}

    def compute_scores(self):

        ids = self.encoder.encode(self.inputText)

        self.lastTokenIDs = ids

        scores = self.embeddingMatrix[ids].mean(axis=0)

        return scores

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def attraction_scores(self):

        scores = self.compute_scores()

        return self.sigmoid(scores)

    def predict(self, threshold=0.6):

        prediction = self.attraction_scores()

        return (prediction > threshold).astype(np.uint8)

    def predict_smts(self, threshold=0.6):

        prediction = self.predict(threshold)

        smts = []

        for i, value in enumerate(prediction):

            if value:

                smts.append(
                    self.IDtoSMT.get(i, f"SMT_{i}")
                )

        return smts
