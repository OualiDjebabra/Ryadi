class Extractor:  # Following PEP8 class naming conventions
    def __init__(self, text: str, unit_symbols: list[str] = None):
        self.input = text.split()  # .split() handles multiple spaces cleanly
        self.extracted = {
            "constants": [], 
            "variables": [], 
            "functions": [], 
            "objective": []
        }
        # Use provided unit symbols or default to an empty list
        self.unit_symbols = unit_symbols if unit_symbols is not None else []

    def is_number(self, word: str) -> bool:
        """Helper to check if a string is a valid integer or float."""
        try:
            float(word)
            return True
        except ValueError:
            return False

    def extract_numerical_data(self):
        # Iterate using index 'i' and current 'word'
        for i, word in enumerate(self.input):
            
            # Check if current word is a valid number
            if self.is_number(word):
                
                # Check if there is a next word, and if that word is a unit symbol
                if i + 1 < len(self.input) and self.input[i + 1] in self.unit_symbols:
                    unit = self.input[i + 1]
                    self.extracted["constants"].append(f"<{word}|{unit}>")

# Initialize with units to check against
extractor = Extractor(
    text="The object weighs 5.5 kg and travels at 5 m/s", 
    unit_symbols=["kg", "m/s"]
)

extractor.extract_numerical_data()
print(extractor.extracted["constants"])
# Output: ['<5.5|kg>', '<5|m/s>']
# Initialize with units to check against
extractor = Extractor(
    text="جسم يزن 5.5 كجم ويسافر بسرعة 5 م/ث",
    unit_symbols=["kg", "m/s", "كجم", "م/ث"]  # Include Arabic unit symbols
)

extractor.extract_numerical_data()
print(extractor.extracted["constants"])
# Output: ['<5.5|kg>', '<5|m/s>']
