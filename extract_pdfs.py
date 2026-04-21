"""
Extract text from PDF documents for analysis
"""
import PyPDF2
import json
from pathlib import Path

def extract_pdf_text(pdf_path):
    """Extract text from PDF file"""
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                text += f"\n\n--- Page {page_num + 1} ---\n\n"
                text += page.extract_text()
    except Exception as e:
        text = f"Error extracting PDF: {str(e)}"
    return text

# Extract Wergonics Logic
wergonics_path = Path("config/Wergonics logic.pdf")
wergonics_text = extract_pdf_text(wergonics_path)

# Extract HIPE Manuscript
hipe_path = Path("config/Postures construction HIPE manuscript_251024_txt.pdf")
hipe_text = extract_pdf_text(hipe_path)

# Extract AutoPosture Report
autoposture_report_path = Path("Report_To_Review/Battery_dismantling_video_Anusree_hipe_report_Autoposture_20260416_150814.pdf")
autoposture_text = extract_pdf_text(autoposture_report_path)

# Extract Wergonic Platform Report
wergonic_report_path = Path("Report_To_Review/Ansure_Battery_dismantling_Wergonic.pdf")
wergonic_text = extract_pdf_text(wergonic_report_path)

# Save extracted texts
output = {
    "wergonics_logic": wergonics_text[:50000],  # Limit size
    "hipe_manuscript": hipe_text[:50000],
    "autoposture_report": autoposture_text[:30000],
    "wergonic_report": wergonic_text[:30000]
}

with open("extracted_pdfs.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print("PDF extraction complete!")
print(f"Wergonics Logic: {len(wergonics_text)} characters")
print(f"HIPE Manuscript: {len(hipe_text)} characters")
print(f"AutoPosture Report: {len(autoposture_text)} characters")
print(f"Wergonic Report: {len(wergonic_text)} characters")
