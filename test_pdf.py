
from pathlib import Path
from src.pdf_reader import extract_text_from_pdf


# Locate our sample PDF
pdf_path = Path(__file__).parent / "documents" / "sample.pdf"

# Extract PDF content
pages = extract_text_from_pdf(pdf_path)

print("\n" + "=" * 50)
print("PDF EXTRACTION RESULTS")
print("=" * 50)

# Display extracted content
for page in pages:

    print(f"\nPAGE NUMBER: {page['page']}")
    print(f"SOURCE: {page['source']}")

    print("\nEXTRACTED TEXT:")
    print(page["text"])

    print("-" * 50)


print("\nPDF extraction completed successfully!")
