class PDFToText:

    def __init__(self):
        self.output_file = "rawText.txt"

    def append_text(self, text):
        with open(self.output_file, "a", encoding="utf-8") as file:
            file.write(text.strip())
            file.write("</endoftext>")


def enter():
    collector = PDFToText()

    while True:
        print("\nPaste the text below.")
        print("Type END on a new line when finished.")
        print("Type EXIT to quit.\n")

        lines = []

        while True:
            line = input()

            if line == "END":
                break

            if line == "EXIT":
                return

            lines.append(line)

        text = "\n".join(lines)
        collector.append_text(text)

        print("Saved.\n")


if __name__ == "__main__":
    enter()
