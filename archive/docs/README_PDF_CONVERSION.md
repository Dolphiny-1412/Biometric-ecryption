# PDF Conversion Guide

## Converting Markdown to PDF

The technical documentation can be converted to PDF using the provided script.

### Quick Conversion

```bash
cd docs
python convert_to_pdf_final.py
```

This will create `Randomized_Multi_Layer_Face_Encryption_Technical_Document.pdf` in the `docs` directory.

### Requirements

The conversion script requires:
- `markdown` - For markdown to HTML conversion
- `xhtml2pdf` - For HTML to PDF conversion

Install with:
```bash
pip install markdown xhtml2pdf
```

### Alternative Methods

If the Python script doesn't work, you can use:

1. **Pandoc** (recommended for best quality):
   ```bash
   pandoc Randomized_Multi_Layer_Face_Encryption_Technical_Document.md -o Randomized_Multi_Layer_Face_Encryption_Technical_Document.pdf
   ```

2. **Online Converters**:
   - https://www.markdowntopdf.com/
   - https://dillinger.io/ (export as PDF)

3. **Browser Print-to-PDF**:
   - Open the markdown file in a markdown viewer
   - Use browser's Print function (Ctrl+P)
   - Save as PDF

### Output

The PDF will be saved as:
```
docs/Randomized_Multi_Layer_Face_Encryption_Technical_Document.pdf
```

