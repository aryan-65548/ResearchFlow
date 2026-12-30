import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://researchflow:researchflow@localhost:5440/researchflow")
# Set to 0 only for local development in browsers that reject Secure cookies on http://localhost.
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "1") != "0"

SESSION_DAYS = 30
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500
