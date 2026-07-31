import numpy as np
import sentencepiece as spm
from pathlib import Path
import os

print(os.getcwd())

class SentencePieceEncoder:

    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor(
            model_file=str(model_path)
        )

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
                 modelPath=Path("components/dzair_ryadi_tokenizer.model"),
                 numSMTs=18):

        self.inputText = inputText
        self.numSMTs = numSMTs

        self.encoder = SentencePieceEncoder(modelPath)

        self.embeddingMatrix = (
            np.random.randn(
                self.encoder.vocab_size,
                self.numSMTs
            ).astype(np.float32) * 0.01
        )
        checkpoint_path = Path(__file__).with_name("ryadi_checkpoint.npz")


        if checkpoint_path.exists():

            checkpoint = np.load(checkpoint_path)

            self.embeddingMatrix = checkpoint["embedding"]

            print("Loaded trained embedding matrix.")

        else:

            print("No trained checkpoint found.")
        self.lastTokenIDs = []

        self.SMTtoID = {"derivative":0,
                        "signTable":1,
                        "change":2,
                        "study":3,
                        "averageVlaueTheorem":4,
                        "show":5,
                        "conclude":6,
                        "limit":7,
                        "calculate":8,
                        "straightAsymptoteOblique":9,
                        "straightRelativePosition":10,
                        "enclosion":11,
                        "alpha":12,
                        "Fimage":13,
                        "graph":14,
                        "function":15,
                        "draw":16,
                        "realMedium":17
                        }
        self.IDtoSMT = {
            0: "derivative",
            1:"signTable",
            2:"change",
            3:"study",
            4:"averageVlaueTheorem",
            5:"show",
            6:"conclude",
            7:"limit",
            8:"calculate",
            9:"straightAsymptoteOblique",
            10:"straightRelativePosition",
            11:"enclosion",
            12:"alpha",
            13:"Fimage",
            14:"graph",
            15:"function",
            16:"draw",
            17:"realMedium"

        }
        self.SMTimportance=[2,2,2,1,2,1,1,2,1,2,2,2,1,2,2,2,1,2]
        self.Vector_solutions=[[1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                           [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
                           [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
                           [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1]

                           ]
        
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
