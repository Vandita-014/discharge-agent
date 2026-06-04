import os
from pypdf import PdfReader


class PDFIngestionEngine:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def extract_text(self) -> str:
        """
        Safely extracts raw text from the target PDF file.
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(
                f"Source file not found at: {self.file_path}")

        try:
            reader = PdfReader(self.file_path)
            extracted_text = ""
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    extracted_text += f"\n--- PAGE {i+1} ---\n{page_text}"
            return extracted_text
        except Exception as e:
            raise RuntimeError(f"PDF extraction failed: {str(e)}")
