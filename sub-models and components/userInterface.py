import math
import random
import os
import importlib.util
from pathlib import Path
import numpy as np

# -----------------------------
# Import model
# -----------------------------
spec = importlib.util.spec_from_file_location(
    "Ryadi_v1_0",
    Path(__file__).with_name("Ryadi-v1.0.py")
)

Ryadi_v1_0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Ryadi_v1_0)

# -----------------------------
# Import extractor
# -----------------------------
spec = importlib.util.spec_from_file_location(
    "extractor",
    Path(__file__).with_name("extractor.py")
)

extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

# -----------------------------
# Import representer
# -----------------------------
spec = importlib.util.spec_from_file_location(
    "explainer",
    Path(__file__).with_name("qwenRepresenter.py")
)

explainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(explainer)


class solve:

    def __init__(self, template, data):
        self.template = template
        self.data = data

    def execute(self):

        namespace = {}

        exec(self.data + "\n" + self.template, namespace)

        return (
            namespace["solution"],
            namespace["DataForNextQuestion"]
        )


class Ryadi:

    def __init__(self, exerciseText):

        self.model = Ryadi_v1_0.Model(inputText=exerciseText)

        self.extractedData = extractor.extractor(
            exerciseText=exerciseText
        )

        self.data = self.extractedData.extract()

        self.Questions = self.extractedData.Questions()

        self.explainer = explainer.represent(
            formattedSolvedExercise=""
        )

    def Solve(self, template):

        solver = solve(template, self.data)

        solutionSteps, solutionData = solver.execute()

        self.data += "\n" + solutionData

        return solutionSteps

    def solvingLoop(self):

        solutionForEachQuestion = []

        for q in self.Questions:

            self.model.inputText = q

            template = self.model.find_solution()

            solutionForEachQuestion.append(
                self.Solve(template)
            )

        return solutionForEachQuestion

    def finalOutput(self):

        self.explainer.formattedSolvedExercise = (
            self.solvingLoop()
        )

        explanation = self.explainer.explain()

        return explanation


class UserInterface:

    def __init__(self):

        self.prompt = ""

    def UserInterface(self):

        while True:

            self.prompt = input(
                "Paste an exercise you want to solve >> "
            )

            if self.prompt == "Exit":
                break

            self.ryadi = Ryadi(self.prompt)

            print(
                self.ryadi.finalOutput()
            )


ui = UserInterface()
ui.UserInterface()
