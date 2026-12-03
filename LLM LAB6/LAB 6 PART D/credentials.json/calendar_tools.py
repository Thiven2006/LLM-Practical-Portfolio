"""Part D - Google Calendar tools. Put credentials.json in the same folder."""
import os
from datetime import datetime, timedelta, timezone

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.tools import tool

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
SL_TIME = timezone(timedelta(hours=5, minutes=30))  # Asia/Colombo


def get_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            creds = None  # token expired or revoked, sign in again

    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
        creds = flow.run_local_server(port=0)

    with open("token.json", "w") as f:
        f.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


@tool
def get_today_schedule() -> str:
    """Get today's events from the user's Google Calendar."""
    start = datetime.now(SL_TIME).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        events = get_service().events().list(
            calendarId="primary",
            timeMin=start.isoformat(),
            timeMax=(start + timedelta(days=1)).isoformat(),
            singleEvents=True,
            orderBy="startTime",
        ).execute().get("items", [])
    except Exception as e:
        return f"Calendar error: {e}"

    if not events:
        return "No events today."

    return "\n".join(
        f"{e['start'].get('dateTime', e['start'].get('date'))} - {e.get('summary', '(no title)')}"
        for e in events
    )


@tool
def create_event(title: str, start_time: str, end_time: str) -> str:
    """Create a Google Calendar event. Times must be in the format YYYY-MM-DDTHH:MM (24 hour)."""
    try:
        start = datetime.fromisoformat(start_time).replace(tzinfo=SL_TIME)
        end = datetime.fromisoformat(end_time).replace(tzinfo=SL_TIME)
        if end <= start:
            return "End time must be after start time."

        answer = input(f"\nCreate '{title}' from {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}? (y/n): ")
        if answer.strip().lower() != "y":
            return "User cancelled. Event not created."

        event = get_service().events().insert(
            calendarId="primary",
            body={
                "summary": title,
                "start": {"dateTime": start.isoformat()},
                "end": {"dateTime": end.isoformat()},
            },
        ).execute()
    except Exception as e:
        return f"Calendar error: {e}"

    return f"Event created: {event.get('htmlLink')}"
