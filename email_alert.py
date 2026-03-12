# ============================================================
# email_alert.py  —  Gmail SMTP alert sender
# ============================================================

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text       import MIMEText
from datetime              import datetime

import config
from utils import build_maps_link


def send_email_alert(latitude=None, longitude=None):
    """
    Send a drowsiness alert email via Gmail SMTP (STARTTLS on port 587).

    Parameters:
        latitude  (float | None) – Current GPS latitude.  Falls back to
                                   config.GPS_LATITUDE when None.
        longitude (float | None) – Current GPS longitude. Falls back to
                                   config.GPS_LONGITUDE when None.

    Returns:
        True  – email was dispatched successfully.
        False – sending failed (error printed; main program continues).
    """

    # Use config defaults when no live GPS data is available
    lat = latitude  if latitude  is not None else config.GPS_LATITUDE
    lon = longitude if longitude is not None else config.GPS_LONGITUDE

    timestamp  = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    maps_link  = build_maps_link(lat, lon)

    # ── Build email body ──────────────────────────────────────────────────────
    subject = "🚨 Driver Drowsiness Alert"

    body = f"""
╔══════════════════════════════════════════════════════╗
       DRIVER DROWSINESS ALERT — IMMEDIATE ACTION NEEDED
╚══════════════════════════════════════════════════════╝

WARNING:  The driver appears to be drowsy or possibly asleep. This condition may lead to loss of control and a potential road accident. Drowsiness detected!

─────────────────────────────────────────────────────
  Date & Time  :  {timestamp}
  Latitude     :  {lat}
  Longitude    :  {lon}
  Location     :  {maps_link}
─────────────────────────────────────────────────────

Please take IMMEDIATE action:
  • Contact the driver.
  • Ensure the vehicle is pulled over safely.
  • Check that the driver is alert before resuming.

─────────────────────────────────────────────────────

    """

    # ── Compose MIME message ──────────────────────────────────────────────────
    msg = MIMEMultipart()
    msg["From"]    = config.SENDER_EMAIL
    msg["To"]      = config.RECEIVER_EMAIL
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    # ── Connect and send via Gmail SMTP (TLS) ─────────────────────────────────
    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=10) as server:
            server.ehlo()
            server.starttls()          # Upgrade connection to TLS
            server.ehlo()
            server.login(config.SENDER_EMAIL, config.APP_PASSWORD)
            server.sendmail(
                config.SENDER_EMAIL,
                config.RECEIVER_EMAIL,
                msg.as_string(),
            )

        print(f"[EMAIL] Alert sent to {config.RECEIVER_EMAIL} at {timestamp}")
        return True

    except smtplib.SMTPAuthenticationError:
        print(
            "[EMAIL ERROR] Authentication failed.\n"
            "  → Verify SENDER_EMAIL and APP_PASSWORD in config.py.\n"
            "  → Make sure you are using a Gmail App Password, not your normal password.\n"
            "  → Guide: https://support.google.com/accounts/answer/185833"
        )
    except smtplib.SMTPConnectError:
        print("[EMAIL ERROR] Could not connect to smtp.gmail.com:587. Check your internet connection.")
    except smtplib.SMTPException as exc:
        print(f"[EMAIL ERROR] SMTP error: {exc}")
    except OSError as exc:
        print(f"[EMAIL ERROR] Network/OS error: {exc}")
    except Exception as exc:
        print(f"[EMAIL ERROR] Unexpected error while sending email: {exc}")

    return False
