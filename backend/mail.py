import logging
import smtplib
import ssl
from email.message import EmailMessage

from backend.config import SMTP_FROM, SMTP_HOST, SMTP_PASSWORD, SMTP_PORT, SMTP_USER

log = logging.getLogger("uvicorn.error")


def send(to: str, subject: str, body: str):
    """Sends one email. A failure is logged and not retried, because the user can ask for another."""
    message = EmailMessage()
    message["From"] = SMTP_FROM
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body)
    try:
        tls = ssl.create_default_context()
        if SMTP_PORT == 465:
            smtp = smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=10, context=tls)
        else:
            smtp = smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10)
        with smtp:
            if SMTP_USER:
                if SMTP_PORT != 465:
                    smtp.starttls(context=tls)
                smtp.login(SMTP_USER, SMTP_PASSWORD)
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException):
        log.exception("Could not send email %r", subject)
