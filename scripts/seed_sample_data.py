"""
scripts/seed_sample_data.py
Demonstrates all scenarios from the test paper using real API calls.
Run after `uvicorn app.main:app` is started.

Usage:
    python scripts/seed_sample_data.py
"""
import asyncio
import json
import httpx

BASE = "http://localhost:8000"


def pretty(label: str, data: dict):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print('='*60)
    print(json.dumps(data, indent=2))


async def main():
    async with httpx.AsyncClient(timeout=30) as client:

        # ─── 1. Upload document 
        print("\n📄 Uploading document...")
        r = await client.post(f"{BASE}/documents/upload", json={
            "userId": "user_001",
            "documentId": "doc_001",
            "text": (
                "Returns are accepted within 7 days of delivery. "
                "Refunds are processed within 5 business days. "
                "To initiate a return, contact our support team with your order number. "
                "Loan applications are processed within 3 business days. "
                "Approved loans are disbursed within 24 hours of approval."
            ),
            "metadata": {"source": "policy_v2", "version": "2024"}
        })
        pretty("POST /documents/upload → Response", r.json())

        # ─── 2a. DocAssist+ Query: neutral question 
        print("\n Query 1: Neutral question about return policy...")
        r = await client.post(f"{BASE}/query", json={
            "userId": "user_001",
            "query": "What is your return policy?"
        })
        pretty("POST /query (neutral question) → Response", r.json())

        # ─── 2b. DocAssist+ Query: angry complaint 
        print("\n Query 2: Angry complaint about refund...")
        r = await client.post(f"{BASE}/query", json={
            "userId": "user_001",
            "query": "This is ridiculous, my refund is still not processed!"
        })
        pretty("POST /query (angry complaint) → Response", r.json())

        # ─── 3. VoiceBot: Scenario 1 — Slot filling 
        print("\n\n  VoiceBot Scenario 1: Slot Filling")
        session = "sess_scenario1"

        r = await client.post(f"{BASE}/chat", json={
            "sessionId": session, "userId": "user_001",
            "message": "Check my loan status"
        })
        pretty("Turn 1 → Bot asks for Loan ID", r.json())

        r = await client.post(f"{BASE}/chat", json={
            "sessionId": session, "userId": "user_001",
            "message": "12345"
        })
        pretty("Turn 2 → Bot returns loan status", r.json())

        # ─── 4. VoiceBot: Scenario 2 — Context continuity 
        print("\n\n  VoiceBot Scenario 2: Context Continuity")
        session = "sess_scenario2"

        r = await client.post(f"{BASE}/chat", json={
            "sessionId": session, "userId": "user_001",
            "message": "I want to raise a complaint"
        })
        pretty("Turn 1 → Bot asks for issue description", r.json())

        r = await client.post(f"{BASE}/chat", json={
            "sessionId": session, "userId": "user_001",
            "message": "Payment failed"
        })
        resp = r.json()
        pretty("Turn 2 → Bot registers complaint + returns ticket ID", resp)

        r = await client.post(f"{BASE}/chat", json={
            "sessionId": session, "userId": "user_001",
            "message": "What is the status?"
        })
        pretty("Turn 3 → Bot uses stored ticket_id for status", r.json())

        # ─── 5. VoiceBot: Scenario 3 — Context switch 
        print("\n\n  VoiceBot Scenario 3: Context Switch")
        session = "sess_scenario3"

        r = await client.post(f"{BASE}/chat", json={
            "sessionId": session, "userId": "user_001",
            "message": "Check my loan status"
        })
        pretty("Turn 1 → Bot asks for Loan ID", r.json())

        r = await client.post(f"{BASE}/chat", json={
            "sessionId": session, "userId": "user_001",
            "message": "Actually I want to raise a complaint"
        })
        pretty("Turn 2 (CONTEXT SWITCH) → Bot resets and handles complaint", r.json())

        print("\n\n All scenarios completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
