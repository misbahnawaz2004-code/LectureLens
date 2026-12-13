
from pypdf import PdfReader
import glob

pdf_files = glob.glob("SPM Lecture *.pdf")

with open("spm_lecture_text.txt", "w", encoding="utf-8") as output:
    for pdf_file in pdf_files:
        reader = PdfReader(pdf_file)

        output.write(f"\n\n===== {pdf_file} =====\n")

        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            output.write(f"\n--- Slide {number} ---\n")
            output.write(text + "\n")

print("Lecture text extracted successfully!")
