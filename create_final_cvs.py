from fpdf import FPDF
import os

if not os.path.exists('MIEI_CV_TEST'): os.makedirs('MIEI_CV_TEST')

cvs = [
    {"file": "1_Denis_Milano_IT.pdf", "loc": "Milano, Italia", "skills": "Informatica Generale, Reti, Supporto Tecnico, Java base."},
    {"file": "2_Sara_Singapore_AI.pdf", "loc": "Singapore", "skills": "Data Science, Deep Learning, Python, Reti Neurali."},
    {"file": "3_Marco_Londra_PM.pdf", "loc": "Londra, UK", "skills": "Project Management, Agile, Scrum, Gestione Budget."},
    {"file": "4_Elena_Boston_Chimica.pdf", "loc": "Boston, USA", "skills": "Chimica Farmaceutica, Sintesi Organica, Analisi HPLC."},
    {"file": "5_Luca_Tokyo_Dev.pdf", "loc": "Tokyo, Japan", "skills": "Software Engineering, Cloud Computing, Kubernetes, Go."}
]

for data in cvs:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(200, 10, txt=f"CURRICULUM VITAE", ln=True, align='C')
    pdf.ln(10)
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, txt=f"CANDIDATO: {data['file'].replace('.pdf', '')}\nSEDE ATTUALE: {data['loc']}\n\nCOMPETENZE PRINCIPALI:\n{data['skills']}\n\nEsperienza lavorativa maturata internamente alla societa'.")
    pdf.output(f"MIEI_CV_TEST/{data['file']}")
    print(f"File generato: {data['file']}")

print("\n--- [OK] I 5 PDF sono pronti nella cartella 'MIEI_CV_TEST' ---")
