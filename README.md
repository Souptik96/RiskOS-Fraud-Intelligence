# Fraud Detector Agent — HF Spaces (Gradio) scaffold

This repo is a deployable Hugging Face Space using Gradio + LangChain-style orchestration for transaction fraud detection.

FEATURES
- Multi-model inference (Hugging Face Inference API)
- Velocity (burst) detection
- Chroma vector store + sentence-transformers embeddings for RAG
- Per-user SQLite storage (register/login)
- CSV & PDF export of flagged results
- Email & Slack alerts hooks

Secrets needed in Space Settings:
- HF_TOKEN
- SENDGRID_API_KEY (or EMAIL_USER/EMAIL_PASS)
- SLACK_WEBHOOK (optional)
- ADMIN_EMAIL (optional)

Deploy:
- Create new Space on Hugging Face, choose `Gradio` Python.
- Push repository files, set secrets, wait for build to complete.
