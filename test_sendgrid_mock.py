import unittest
from unittest.mock import patch, MagicMock
from src.live.action import _send_via_sendgrid
from src.common.config import settings

class TestSendGridImplementation(unittest.TestCase):
    @patch('src.live.action.requests.post')
    def test_send_via_sendgrid_payload_and_headers(self, mock_post):
        # Setup mock environment
        settings.sendgrid_api_key = "test_mock_api_key"
        settings.email_from = "david1hany@gmail.com"
        
        # Setup mock response
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp
        
        # Test inputs
        recipients = ["alert1@example.com", "alert2@example.com"]
        subject = "Test Fraud Alert"
        body = "This is a test alert body."
        
        # Call the function
        success, error = _send_via_sendgrid(recipients, subject, body)
        
        # Verify success
        self.assertTrue(success)
        self.assertIsNone(error)
        
        # Verify requests.post was called exactly once
        mock_post.assert_called_once()
        
        # Extract the arguments passed to requests.post
        call_args, call_kwargs = mock_post.call_args
        
        # Verify URL
        self.assertEqual(call_args[0], "https://api.sendgrid.com/v3/mail/send")
        
        # Verify Headers
        headers = call_kwargs.get("headers")
        self.assertIsNotNone(headers)
        self.assertEqual(headers["Authorization"], "Bearer test_mock_api_key")
        
        # Verify JSON payload shape
        payload = call_kwargs.get("json")
        self.assertIsNotNone(payload)
        
        # Check personalizations structure
        self.assertIn("personalizations", payload)
        self.assertEqual(len(payload["personalizations"]), 1)
        self.assertIn("to", payload["personalizations"][0])
        self.assertEqual(len(payload["personalizations"][0]["to"]), 2)
        self.assertEqual(payload["personalizations"][0]["to"][0]["email"], "alert1@example.com")
        self.assertEqual(payload["personalizations"][0]["to"][1]["email"], "alert2@example.com")
        
        # Check from email
        self.assertEqual(payload["from"]["email"], "david1hany@gmail.com")
        
        # Check subject
        self.assertEqual(payload["subject"], "Test Fraud Alert")
        
        # Check content structure
        self.assertIn("content", payload)
        self.assertEqual(len(payload["content"]), 1)
        self.assertEqual(payload["content"][0]["type"], "text/plain")
        self.assertEqual(payload["content"][0]["value"], "This is a test alert body.")

if __name__ == '__main__':
    unittest.main()
