<<<<<<< HEAD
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
=======
---
title: Fraud Detector App
emoji: 💬
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 5.0.1
app_file: app.py
pinned: false
license: mit
short_description: Financial Fraud Detection using LangChain + Open Source + HF
---

An example chatbot using [Gradio](https://gradio.app), [`huggingface_hub`](https://huggingface.co/docs/huggingface_hub/v0.22.2/en/index), and the [Hugging Face Inference API](https://huggingface.co/docs/api-inference/index).
>>>>>>> e5e8209d0960e36a546985ba6fee94541ded8400
