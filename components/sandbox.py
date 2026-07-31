import math
import random
import os
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location(
    "Ryadi_v1_0",
    Path(__file__).with_name("Ryadi-v1.0.py")
)

Ryadi_v1_0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Ryadi_v1_0)

model = Ryadi_v1_0.Model(inputText="")

while True:

    text = input("\nQuestion (type 'exit' to quit): ")

    if text.lower() == "exit":
        break

    model.inputText = text

    scores = model.attraction_scores()
    prediction = model.predict()

    print("\n========== RT SCORES ==========\n")

    for i, score in enumerate(scores):

        name = model.IDtoSMT[i]

        print(
            f"{i:02d} | {name:<30}"
            f"| score = {score:.4f}"
            f"| RT = {prediction[i]}"
        )

    print("\nBoolean vector:")
    print(prediction)

    # ==================================================
    # Template ranking (same algorithm as find_solution)
    # ==================================================

    ranking = []

    for idx, vector in enumerate(model.Vector_solutions):

        matching = 0
        false_diff = 0
        true_diff = 0

        for rt, sol in zip(range(model.numSMTs), zip(prediction, vector)):

            x, y = sol

            if x == 1 and y == 1:
                matching += model.SMTimportance[rt]

            if x == 0 and y == 1:
                false_diff -= 0.5 * model.SMTimportance[rt]

            if x == 1 and y == 0:
                true_diff -= 2 * model.SMTimportance[rt]

        final_score = matching + false_diff + true_diff

        ranking.append(
            (
                idx,
                final_score,
                vector
            )
        )

    ranking.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print("\n========== TEMPLATE RANKING ==========\n")

    for rank, (idx, score, vector) in enumerate(ranking, start=1):

        print(
            f"Rank {rank:02d} "
            f"| Template #{idx}"
            f" | Score = {score:6.2f}"
            f" | Vector = {vector}"
        )

    best = ranking[0]

    print("\nBest template:")
    print(f"Template #{best[0]}")
    print(f"Score      : {best[1]:.2f}")
