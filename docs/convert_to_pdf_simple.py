"""
Convert Markdown Technical Document to PDF (Simple Version)
Uses markdown + reportlab (pure Python, no system dependencies)
"""

import os
import sys
import markdown
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportdown import MarkdownToRl
import re

def convert_markdown_to_pdf(md_file, pdf_file):
    """
    Convert markdown file to PDF using reportlab.
    
    Args:
        md_file: Path to input markdown file
        pdf_file: Path to output PDF file
    """
    print(f"Reading markdown file: {md_file}")
    
    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Convert markdown to HTML first (for better formatting)
    print("Converting markdown to HTML...")
    html_content = markdown.markdown(
        md_content,
        extensions=['extra', 'tables', 'codehilite'],
        extension_configs={
            'codehilite': {
                'use_pygments': False
            }
        }
    )
    
    # Create PDF using reportlab
    print("Creating PDF with reportlab...")
    doc = SimpleDocTemplate(
        pdf_file,
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm
    )
    
    # Styles
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor='#1a1a1a',
        spaceAfter=12,
        alignment=TA_CENTER
    )
    
    heading1_style = ParagraphStyle(
        'CustomHeading1',
        parent=styles['Heading1'],
        fontSize=18,
        textColor='#2a2a2a',
        spaceAfter=10,
        spaceBefore=12
    )
    
    heading2_style = ParagraphStyle(
        'CustomHeading2',
        parent=styles['Heading2'],
        fontSize=14,
        textColor='#3a3a3a',
        spaceAfter=8,
        spaceBefore=10
    )
    
    heading3_style = ParagraphStyle(
        'CustomHeading3',
        parent=styles['Heading3'],
        fontSize=12,
        textColor='#4a4a4a',
        spaceAfter=6,
        spaceBefore=8
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=11,
        textColor='#333333',
        alignment=TA_JUSTIFY,
        spaceAfter=6
    )
    
    code_style = ParagraphStyle(
        'CustomCode',
        parent=styles['Code'],
        fontSize=9,
        fontName='Courier',
        textColor='#000000',
        backColor='#f5f5f5',
        leftIndent=20,
        rightIndent=20,
        spaceAfter=10
    )
    
    # Build story (content)
    story = []
    
    # Parse HTML and convert to reportlab elements
    from html.parser import HTMLParser
    from io import StringIO
    
    class HTMLToRLParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.story = []
            self.current_style = normal_style
            self.current_text = []
            self.in_code = False
            self.in_pre = False
            
        def handle_starttag(self, tag, attrs):
            if tag == 'h1':
                self.current_style = title_style
            elif tag == 'h2':
                self.current_style = heading1_style
            elif tag == 'h3':
                self.current_style = heading2_style
            elif tag == 'h4':
                self.current_style = heading3_style
            elif tag in ['code', 'pre']:
                self.in_code = True
            elif tag == 'p':
                self.current_style = normal_style
                
        def handle_endtag(self, tag):
            if tag in ['h1', 'h2', 'h3', 'h4', 'p']:
                if self.current_text:
                    text = ''.join(self.current_text).strip()
                    if text:
                        # Clean HTML entities
                        text = text.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
                        self.story.append(Paragraph(text, self.current_style))
                        self.story.append(Spacer(1, 0.2*cm))
                    self.current_text = []
            elif tag in ['code', 'pre']:
                self.in_code = False
                
        def handle_data(self, data):
            if data.strip():
                self.current_text.append(data)
    
    # Simple approach: convert HTML to plain text with basic formatting
    print("Processing content...")
    
    # Remove HTML tags and extract text
    from html import unescape
    import html.parser
    
    class TextExtractor(html.parser.HTMLParser):
        def __init__(self):
            super().__init__()
            self.text = []
            self.current_tag = None
            
        def handle_starttag(self, tag, attrs):
            self.current_tag = tag
            
        def handle_endtag(self, tag):
            if tag in ['h1', 'h2', 'h3', 'h4', 'p']:
                self.text.append('\n\n')
            self.current_tag = None
            
        def handle_data(self, data):
            if self.current_tag in ['h1', 'h2', 'h3', 'h4']:
                self.text.append(f'\n\n{data}\n')
            else:
                self.text.append(data)
    
    extractor = TextExtractor()
    extractor.feed(html_content)
    plain_text = unescape(''.join(extractor.text))
    
    # Split into paragraphs and process
    paragraphs = plain_text.split('\n\n')
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        # Determine style based on content
        if para.startswith('# '):
            story.append(Paragraph(para[2:], title_style))
            story.append(Spacer(1, 0.5*cm))
        elif para.startswith('## '):
            story.append(Paragraph(para[3:], heading1_style))
            story.append(Spacer(1, 0.3*cm))
        elif para.startswith('### '):
            story.append(Paragraph(para[4:], heading2_style))
            story.append(Spacer(1, 0.2*cm))
        elif para.startswith('#### '):
            story.append(Paragraph(para[5:], heading3_style))
            story.append(Spacer(1, 0.15*cm))
        elif para.startswith('```') or para.startswith('    '):
            # Code block
            story.append(Preformatted(para, code_style))
            story.append(Spacer(1, 0.2*cm))
        else:
            # Regular paragraph
            # Escape special characters for reportlab
            para = para.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            story.append(Paragraph(para, normal_style))
            story.append(Spacer(1, 0.2*cm))
    
    # Build PDF
    print("Building PDF...")
    doc.build(story)
    
    print(f"✅ PDF created successfully: {pdf_file}")
    return True


def main():
    """Main function."""
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Input and output files
    md_file = os.path.join(script_dir, "Randomized_Multi_Layer_Face_Encryption_Technical_Document.md")
    pdf_file = os.path.join(script_dir, "Randomized_Multi_Layer_Face_Encryption_Technical_Document.pdf")
    
    if not os.path.exists(md_file):
        print(f"❌ Error: Markdown file not found: {md_file}")
        sys.exit(1)
    
    print("="*70)
    print("Markdown to PDF Converter (Simple Version)")
    print("="*70)
    print(f"Input:  {md_file}")
    print(f"Output: {pdf_file}")
    print("="*70)
    
    try:
        success = convert_markdown_to_pdf(md_file, pdf_file)
        if success:
            print("\n" + "="*70)
            print("✅ Conversion completed successfully!")
            print(f"📄 PDF file: {pdf_file}")
            print("="*70)
    except Exception as e:
        print(f"\n❌ Error during conversion: {e}")
        import traceback
        traceback.print_exc()
        print("\n💡 Alternative: Use an online converter or install pandoc:")
        print("  - Online: https://www.markdowntopdf.com/")
        print("  - Pandoc: https://pandoc.org/installing.html")
        sys.exit(1)


if __name__ == "__main__":
    main()

