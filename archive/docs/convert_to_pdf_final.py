"""
Convert Markdown Technical Document to PDF
Uses markdown -> HTML -> PDF (xhtml2pdf, pure Python)
"""

import os
import sys
import markdown
from xhtml2pdf import pisa
from io import BytesIO

def convert_markdown_to_pdf(md_file, pdf_file):
    """
    Convert markdown file to PDF.
    
    Args:
        md_file: Path to input markdown file
        pdf_file: Path to output PDF file
    """
    print(f"Reading markdown file: {md_file}")
    
    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Convert markdown to HTML
    print("Converting markdown to HTML...")
    html_content = markdown.markdown(
        md_content,
        extensions=['extra', 'tables', 'codehilite', 'toc'],
        extension_configs={
            'codehilite': {
                'use_pygments': False
            }
        }
    )
    
    # Create full HTML document with CSS styling
    html_document = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            body {{
                font-family: 'Times New Roman', serif;
                font-size: 11pt;
                line-height: 1.6;
                color: #333;
                margin: 0;
                padding: 20px;
            }}
            h1 {{
                font-size: 24pt;
                font-weight: bold;
                margin-top: 1.5em;
                margin-bottom: 0.5em;
                color: #1a1a1a;
                page-break-after: avoid;
            }}
            h2 {{
                font-size: 18pt;
                font-weight: bold;
                margin-top: 1.2em;
                margin-bottom: 0.4em;
                color: #2a2a2a;
                page-break-after: avoid;
            }}
            h3 {{
                font-size: 14pt;
                font-weight: bold;
                margin-top: 1em;
                margin-bottom: 0.3em;
                color: #3a3a3a;
                page-break-after: avoid;
            }}
            h4 {{
                font-size: 12pt;
                font-weight: bold;
                margin-top: 0.8em;
                margin-bottom: 0.2em;
                color: #4a4a4a;
            }}
            p {{
                margin-top: 0.5em;
                margin-bottom: 0.5em;
                text-align: justify;
            }}
            code {{
                font-family: 'Courier New', monospace;
                font-size: 10pt;
                background-color: #f5f5f5;
                padding: 2px 4px;
                border-radius: 3px;
            }}
            pre {{
                font-family: 'Courier New', monospace;
                font-size: 9pt;
                background-color: #f5f5f5;
                padding: 10px;
                border: 1px solid #ddd;
                border-radius: 4px;
                overflow-x: auto;
                page-break-inside: avoid;
            }}
            pre code {{
                background-color: transparent;
                padding: 0;
            }}
            blockquote {{
                margin-left: 2em;
                padding-left: 1em;
                border-left: 3px solid #ccc;
                color: #666;
                font-style: italic;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 1em 0;
                page-break-inside: avoid;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 8px;
                text-align: left;
            }}
            th {{
                background-color: #f2f2f2;
                font-weight: bold;
            }}
            ul, ol {{
                margin-top: 0.5em;
                margin-bottom: 0.5em;
                padding-left: 2em;
            }}
            li {{
                margin-top: 0.3em;
                margin-bottom: 0.3em;
            }}
            hr {{
                border: none;
                border-top: 2px solid #ccc;
                margin: 2em 0;
            }}
            .math {{
                font-family: 'Times New Roman', serif;
                font-style: italic;
                margin: 1em 0;
                text-align: center;
                background-color: #f9f9f9;
                padding: 0.5em;
                border-left: 3px solid #4a90e2;
            }}
            span.math {{
                display: inline;
                margin: 0;
                padding: 0.2em 0.4em;
                background-color: #f0f0f0;
                border-left: 2px solid #4a90e2;
            }}
            strong {{
                font-weight: bold;
            }}
            em {{
                font-style: italic;
            }}
        </style>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    # Convert HTML to PDF
    print("Converting HTML to PDF...")
    try:
        result_file = open(pdf_file, "w+b")
        pisa_status = pisa.CreatePDF(
            BytesIO(html_document.encode('utf-8')),
            dest=result_file
        )
        result_file.close()
        
        if pisa_status.err:
            print(f"Warning: Some errors occurred during PDF creation")
            print(f"   Errors: {pisa_status.err}")
            return False
        else:
            print(f"PDF created successfully: {pdf_file}")
            return True
            
    except Exception as e:
        print(f"Error creating PDF: {e}")
        import traceback
        traceback.print_exc()
        return False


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
    print("Markdown to PDF Converter")
    print("="*70)
    print(f"Input:  {md_file}")
    print(f"Output: {pdf_file}")
    print("="*70)
    
    success = convert_markdown_to_pdf(md_file, pdf_file)
    
    if success:
        print("\n" + "="*70)
        print("Conversion completed successfully!")
        print(f"PDF file: {pdf_file}")
        print("="*70)
    else:
        print("\n" + "="*70)
        print("Conversion failed.")
        print("\n💡 Alternative options:")
        print("  1. Use online converter: https://www.markdowntopdf.com/")
        print("  2. Install pandoc: https://pandoc.org/installing.html")
        print("     Then: pandoc input.md -o output.pdf")
        print("="*70)
        sys.exit(1)


if __name__ == "__main__":
    main()

