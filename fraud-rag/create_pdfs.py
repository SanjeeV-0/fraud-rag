from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def create_pdf(filename, content):
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    y_position = height - 50
    for line in content.split("\n"):
        c.drawString(50, y_position, line)
        y_position -= 15
        if y_position < 50:  # new page if too low
            c.showPage()
            y_position = height - 50
    c.save()

fraud_guide_content = """Fraud Detection Guide
---------------------
1. Always verify suspicious transactions.
2. Monitor unusual spending patterns.
3. Educate customers on phishing risks.
4. Use multi-factor authentication."""

rules_content = """Fraud Detection Rules
---------------------
1. Transactions over $10,000 require manual review.
2. Flag accounts with more than 5 failed login attempts.
3. Block IPs from blacklisted countries.
4. Investigate multiple withdrawals in under 10 minutes."""

create_pdf("data/fraud_guide.pdf", fraud_guide_content)
create_pdf("data/rules.pdf", rules_content)

print("PDFs created successfully!")
