from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

def create_single_page_omr(filename="OMR_Sheet.pdf", num_questions=25):
    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.drawString(200, height - 40, "Sample OMR Sheet - 25 Questions")

    # Layout
    left_margin = 50
    right_margin = width / 2 + 20
    top_margin = height - 80
    row_height = 25
    col_width = 55

    c.setFont("Helvetica", 11)

    for q in range(1, num_questions + 1):
        # Decide column (first 13 left, rest right)
        if q <= num_questions // 2 + num_questions % 2:  
            x_offset = left_margin
            y = top_margin - (q - 1) * row_height
        else:
            x_offset = right_margin
            y = top_margin - (q - (num_questions // 2 + num_questions % 2) - 1) * row_height

        # Draw question number
        c.drawString(x_offset, y, f"Q{q:02d}")

        # Draw option bubbles
        options = ["A", "B", "C", "D"]
        x = x_offset + 40
        for opt in options:
            c.circle(x, y, 8)  # bubble
            c.drawString(x + 12, y - 4, opt)
            x += col_width

    c.save()
    print(f"✅ OMR sheet saved as {filename}")

if __name__ == "__main__":
    create_single_page_omr()
