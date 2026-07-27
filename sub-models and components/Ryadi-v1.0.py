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
        self.SMTimportance=[]
        self.Vector_solutions=[]
        self.solutions=[]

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


    """def get_solution(self):

        prediction = self.predict()

        if prediction in self.Vector_solutions:
            return self.solutions[self.Vector_solutions.index(prediction)]

        else:

            matching_count = []
            False_diff = []

            # Compute scores for every solution vector
            for vector in self.Vector_solutions:

                count1 = 0
                count2 = 0

                for x, y in zip(vector, prediction):

                    if x == 1 and y == 1:
                        count1 += 1

                    if x == 0 and y == 1:
                        count2 += 1

                matching_count.append(count1)
                False_diff.append(count2)

            max_matching_count = max(matching_count)
            min_false_diff = min(False_diff)

            indecies = []

            # Find all vectors having the maximum matching count
            for i, value in enumerate(matching_count):
                if value == max_matching_count:
                    indecies.append(i)

            # Only one winner
            if len(indecies) == 1:
                return self.solutions[indecies[0]]

            # Tie breaking
            else:

                false_diff_minus_min_false_diff = []

                for index in indecies:
                    false_diff_minus_min_false_diff.append(
                        False_diff[index] - min_false_diff
                    )

                min_false_diff_minus_min_false_diff = min(
                    false_diff_minus_min_false_diff
                )

                best_position = false_diff_minus_min_false_diff.index(
                    min_false_diff_minus_min_false_diff
                )

                index_min_false_diff_minus_min_false_diff = indecies[best_position]

                return self.solutions[index_min_false_diff_minus_min_false_diff]"""
                

    def find_solution(self):

        prediction = self.predict()

        # Exact match
        if prediction in self.Vector_solutions:
            return self.solutions[self.Vector_solutions.index(prediction)]

        else:

            matching = []
            False_diff = []
            True_diff = []

            # Compute scores for every solution vector
            for vector in self.Vector_solutions:

                count1 = 0
                count2 = 0
                count3 = 0

                for index, (x, y) in enumerate(zip(prediction, vector)):

                    # Matching SMTs
                    if x == 1 and y == 1:
                        count1 += self.SMTimportance[index]

                    # Extra SMTs
                    if x == 0 and y == 1:
                        count2 -= 0.5 * self.SMTimportance[index]

                    # Missing SMTs
                    if x == 1 and y == 0:
                        count3 -= 2 * self.SMTimportance[index]

                # Save ONE score for this solution
                matching.append(count1)
                False_diff.append(count2)
                True_diff.append(count3)

            # Final score for every solution
            scores = []

            for i in range(len(self.Vector_solutions)):
                scores.append(
                    matching[i] +
                    False_diff[i] +
                    True_diff[i]
                )

            # Best solution
            Best_Rank = scores.index(max(scores))

            # Ranking (highest score first)
            """ranking = sorted(
                enumerate(scores),
                key=lambda x: x[1],
                reverse=True
            )"""

            return self.solutions[Best_Rank]
