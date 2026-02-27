from fpdf import FPDF
import os

class TechnicalDocPDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Hope RAG Project: Technical Documentation', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def create_pdf(input_file, output_file):
    pdf = TechnicalDocPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=11)
    
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                pdf.ln(5)
                continue
            
            # Handle headers
            if line.startswith('## '):
                pdf.set_font("Arial", 'B', 14)
                pdf.ln(5)
                pdf.multi_cell(0, 10, line.replace('## ', ''))
                pdf.set_font("Arial", '', 11)
            elif line.startswith('### '):
                pdf.set_font("Arial", 'B', 12)
                pdf.ln(2)
                pdf.multi_cell(0, 8, line.replace('### ', ''))
                pdf.set_font("Arial", '', 11)
            elif line.startswith('# '):
                pdf.set_font("Arial", 'B', 16)
                pdf.multi_cell(0, 12, line.replace('# ', ''), align='C')
                pdf.set_font("Arial", '', 11)
            elif line.startswith('- '):
                pdf.multi_cell(0, 8, '    • ' + line[2:])
            elif '|' in line and '---' not in line:
                # Basic table handling
                pdf.set_font("Courier", size=10)
                pdf.multi_cell(0, 6, line)
                pdf.set_font("Arial", '', 11)
            else:
                pdf.multi_cell(0, 8, line)

    pdf.output(output_file)
    print(f"✅ PDF created successfully at: {output_file}")

if __name__ == "__main__":
    create_pdf('documentation_source.txt', 'Hope_RAG_Documentation.pdf')
