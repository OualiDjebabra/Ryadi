import math
import importlib.util
from pathlib import Path



spec = importlib.util.spec_from_file_location(
    "Ryadi_v1_0",
    Path(__file__).with_name("Ryadi-v1.0.py")
)
Ryadi_v1_0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Ryadi_v1_0)

class train:
    def __init__(self, lr):
        self.model=Ryadi_v1_0.Model(inputText="Sample input text for training")
        self.samples=None
        self.target_SMTs=[]
        self.lr=lr
        with open("dataset/arabic-math-corpus.txt", "r", encoding="utf-8") as f:
            self.samples = f.read().split("\\END_OF_SAMPLE")


    def binary_cross_entropy(self,prediction, target):

        epsilon = 1e-7

        loss = 0.0

        for p, y in zip(prediction, target):

            # Prevent log(0)
            p = max(epsilon, min(1 - epsilon, p))

            loss += y * math.log(p) + (1 - y) * math.log(1 - p)

        return -loss / len(prediction)

    def gradient(self, prediction, target):
        gradients = prediction - target
        return gradients

    def train_model(self):
        for sample in self.samples:
            self.model.inputText = sample
            SMTs = self.model.predict_smts()
            if SMTs == self.target_SMTs[self.samples.index(sample)]:
                print(f"Step {self.samples.index(sample)}, Loss: Prediction matches target SMTs, no need for update.")
            else:
                print(
                    f"Step {self.samples.index(sample)}, Loss:{self.binary_cross_entropy(self.model.attraction_scores(), self.target_SMTs[self.samples.index(sample)])} ")
                for token_id in self.model.lastTokenIDs:
                    self.model.embeddingMatrix[token_id] -= self.lr * self.gradient(self.model.attraction_scores(), self.target_SMTs[self.samples.index(sample)])
                

                

