import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://researchflow:researchflow@localhost:5440/researchflow")

# Signs access tokens and email codes. The API refuses to start without it.
JWT_SECRET = os.getenv("JWT_SECRET", "")
# Set to 0 only for local development in browsers that reject Secure cookies on http://localhost.
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "1") != "0"
ACCESS_MINUTES = 15
SESSION_DAYS = 30

# The defaults reach the Mailpit container in compose.yaml.
SMTP_HOST = os.getenv("SMTP_HOST", "localhost")
SMTP_PORT = int(os.getenv("SMTP_PORT", "1025"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", "ResearchFlow <noreply@localhost>")

MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_USER_BYTES = 250 * 1024 * 1024
