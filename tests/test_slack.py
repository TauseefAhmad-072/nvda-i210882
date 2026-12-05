import os
import requests
from dotenv import load_dotenv

load_dotenv()

url = os.getenv("SLACK_WEBHOOK_URL")

response = requests.post(
    url,
    json={"text": "NVDA MLOps: Slack integration test successful!"},
    timeout=10
)

response.raise_for_status()
print("Slack notification sent!")