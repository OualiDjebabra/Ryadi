import re
import math
import random
import os
import importlib.util
from pathlib import Path
import numpy as np

# ===========================
# Load model
# ===========================

spec = importlib.util.spec_from_file_location(
    "Ryadi_v1_0",
    Path(__file__).with_name("Ryadi-v1.0.py")
)

Ryadi_v1_0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Ryadi_v1_0)


class Train:

    def __init__(self, lr, epochs):
        self.epochs=epochs
        self.lr = lr

        self.model = Ryadi_v1_0.Model(inputText="")

        # -------------------------
        # Load previous checkpoint
        # -------------------------

        self.start_epoch = 0

        if os.path.exists("ryadi_checkpoint.npz"):

            checkpoint = np.load("ryadi_checkpoint.npz")

            self.model.embeddingMatrix = checkpoint["embedding"]

            self.start_epoch = int(checkpoint["epoch"])

            self.lr = float(checkpoint["learning_rate"])

            print(f"Checkpoint loaded (Epoch {self.start_epoch})")

        else:

            print("No checkpoint found. Starting new training.")

        # -------------------------
        # Load dataset
        # -------------------------


        with open(
            "components/rawText.txt",
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

        self.samples = [

            sample.strip()

            for sample in re.findall(
                r"<q>(.*?)(?=<q>|<context>|<endOfExercise>|$)",
                text,
                flags=re.DOTALL
            )

            if sample.strip()

        ]


        # Fill this with one 400-dim boolean vector
        # for every sample.
        self.target_SMTs = np.array([
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1]
        ], dtype=np.float32)

    # =======================================
    # Binary Cross Entropy
    # =======================================

    def binary_cross_entropy(self, prediction, target):

        epsilon = 1e-7

        prediction = np.clip(
            prediction,
            epsilon,
            1 - epsilon
        )

        return -np.mean(

            target * np.log(prediction)

            +

            (1 - target)

            * np.log(1 - prediction)

        )

    # =======================================

    def gradient(self, prediction, target):

        return prediction - target

    # =======================================

    def accuracy(self):

        correct = 0

        for sample, target in zip(
                self.samples,
                self.target_SMTs):

            self.model.inputText = sample

            prediction = self.model.predict()

            if np.array_equal(
                    prediction,
                    target):

                correct += 1

        return correct / len(self.samples)

    # =======================================

    def save_checkpoint(self, epoch):
        epochs=self.epochs
        np.savez(

            "ryadi_checkpoint.npz",

            embedding=self.model.embeddingMatrix,

            epoch=epoch,

            learning_rate=self.lr,

            vocab_size=self.model.encoder.vocab_size,

            num_smts=self.model.numSMTs

        )

    # =======================================

    def train_model(self):
        epochs=self.epochs
        if len(self.samples) != len(self.target_SMTs):

            raise ValueError(
                "Each sample must have one target vector."
            )

        for epoch in range(
                self.start_epoch,
                epochs):

            # Shuffle dataset every epoch

            combined = list(
                zip(
                    self.samples,
                    self.target_SMTs
                )
            )

            random.shuffle(combined)

            self.samples, self.target_SMTs = map(
                list,
                zip(*combined)
            )

            total_loss = 0.0

            for sample, target in zip(
                    self.samples,
                    self.target_SMTs):

                # ------------------
                # Forward
                # ------------------

                self.model.inputText = sample

                prediction = (
                    self.model.attraction_scores()
                )

                # ------------------
                # Loss
                # ------------------

                loss = self.binary_cross_entropy(
                    prediction,
                    target
                )

                total_loss += loss

                # ------------------
                # Gradient
                # ------------------

                gradient = self.gradient(
                    prediction,
                    target
                )

                # ------------------
                # Weight update
                # ------------------

                

                for token_id in set(self.model.lastTokenIDs):
                    self.model.embeddingMatrix[token_id] -= self.lr * gradient

            average_loss = (
                total_loss /
                len(self.samples)
            )

            accuracy = (
                self.accuracy() * 100
            )

            print(
                f"Epoch {epoch + 1} "
                f"| Loss = {average_loss:.6f} "
                f"| Accuracy = {accuracy:.2f}%"
            )

            self.save_checkpoint(epoch + 1)

        print("Training finished.")


if __name__ == "__main__":

    trainer = Train(lr=0.001, epochs=10000)

    # ==========================================
    # TEMPORARY: Dummy targets for testing only
    # ==========================================



    

    trainer.train_model()
