# Ad Creative Intelligence Platform

Predicts classified-ad deal probability from a multimodal model (tabular features +
multilingual MiniLM text embeddings + CLIP image embeddings), explains the prediction
with an occlusion-sensitivity heatmap, and optionally runs an LLM-driven agent that
rewrites the title/description and adjusts price to improve the predicted score.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploying

This app is built for [Streamlit Community Cloud](https://share.streamlit.io):
point it at this repo with `streamlit_app.py` as the entrypoint.

### Optional: LLM critique / agentic optimization

The rule-based critique and the core prediction + heatmap work with no configuration.
For the LLM critique and agentic optimizer, set one of these as an app secret:

- `GROQ_API_KEY` (Groq)
- `MISTRAL_API_KEY` (Mistral)

On Streamlit Community Cloud: App settings → Secrets, add:

```toml
GROQ_API_KEY = "..."
```
