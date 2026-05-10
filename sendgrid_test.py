import os
from src.live.action import _send_via_sendgrid
from src.common.config import settings

def main():
    if not settings.sendgrid_api_key:
        print("ERROR: SENDGRID_API_KEY environment variable is not set!")
        return
    
    print("Testing SendGrid API...")
    print(f"Sender (From): {settings.email_from}")
    print(f"Recipient (To): {settings.alert_emails[0] if settings.alert_emails else 'test@example.com'}")
    
    success, error = _send_via_sendgrid(
        recipients=settings.alert_emails if settings.alert_emails else ["test@example.com"],
        subject="SendGrid Verification Test",
        body="If you receive this email, your SendGrid Single Sender Verification has been successfully configured and the API is working!"
    )
    
    if success:
        print("\n✅ SUCCESS: The test email was sent successfully!")
        print("Your 403 Forbidden issue has been resolved.")
    else:
        print("\n❌ FAILED to send email.")
        print(f"Error Details: {error}")

if __name__ == '__main__':
    main()
