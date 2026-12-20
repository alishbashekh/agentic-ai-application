# Agentic AI System on AWS

FastAPI agent using the Gemini API with three tools (current time, calculator, server status). Every request is logged to PostgreSQL. Served behind Nginx on an Ubuntu EC2 instance.

## Setup
1. Create a PostgreSQL database and user, then run `schema.sql`.
2. `python3 -m venv venv && source venv/bin/activate`
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and fill in your own values.
5. Run: `uvicorn app:app --host 127.0.0.1 --port 8000`

Endpoints: `/` (web page), `POST /ask`, `/history`, `/health`.
