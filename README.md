# Ad Creative Intelligence Platform

An end-to-end multimodal classified-ad intelligence system that predicts how likely an ad is to convert into a successful deal, explains the prediction visually, and can suggest improvements using an LLM-driven optimization loop.

This project blends:
- structured tabular metadata such as region, city, category, price, and item sequence
- multilingual text embeddings from a sentence-transformer model
- visual embeddings from CLIP for the uploaded ad image
- a fused neural network that produces a deal-probability score
- explainability via occlusion-based saliency heatmaps
- optional LLM critique and rewriting for ad optimization

The app is packaged as a Streamlit interface and is designed for quick experimentation with ad creative quality and pricing strategy.

---

## Project summary

The system predicts a deal probability for a classified ad using a multimodal model built from:

- categorical attributes: region, city, parent category, category, param fields, user type
- numerical features: price and item sequence number
- text: title + description combined into a multilingual text representation
- image: uploaded product photo encoded via CLIP

The model outputs a scalar score in the range $[0, 1]$, which is interpreted as the estimated probability of a successful deal. The application then:

1. shows the predicted score
2. provides a rule-based critique
3. optionally generates an LLM critique
4. creates an occlusion heatmap to explain which image regions matter most
5. optionally runs an agent that rewrites the ad and tests cheaper price variants to improve score

---

## Main features

### 1. Multimodal prediction engine
The core model lives in [inference.py](inference.py). It uses:
- category embedding layers for categorical values
- numeric preprocessing with log transformation and scaling
- multilingual MiniLM sentence embeddings for text
- CLIP image embeddings for the ad image
- a fused regression head to predict deal probability

This architecture allows the model to reason across both metadata and creative content rather than relying only on listing price or category history.

### 2. Explainability through occlusion heatmaps
The occlusion sensitivity method progressively masks image regions and measures how much the predicted score changes. Regions whose masking causes a larger score drop are considered more influential to the prediction.

This makes the system more transparent and helps users understand what visual elements are driving the estimate.

### 3. Rule-based and LLM-based critique
The app gives a fast automated critique based on simple heuristics:
- short titles
- weak descriptions
- missing or unrealistic prices
- low confidence scores

When an API key is configured, an LLM additionally provides a more nuanced critique using the ad content and category metadata.

### 4. Agentic optimization loop
The optimization layer can:
- generate a rewritten title and description
- suggest price reductions within a controlled range
- score each variant with the same model
- keep the best-performing version

This creates a lightweight optimization pipeline rather than a plain static prediction app.

---

## Repository structure

```text
adcreative/
├── inference.py              # multimodal model, preprocessing, heatmap logic, critique logic
├── llm_layer.py              # OpenAI-compatible LLM integration and optimization loop
├── streamlit_app.py          # Streamlit UI and app flow
├── mm_full.pth               # trained model weights
├── preprocess.pkl            # preprocessing metadata: encoders + scaler + category metadata
├── requirements.txt          # Python dependencies
├── README.md                 # project documentation
└── .streamlit/               # optional Streamlit config (if present locally)
```

> The actual runtime depends on the presence of `preprocess.pkl` and the model checkpoint. These are essential preprocessing artifacts used by the app.

---

## How the model works

### Input signals
The app accepts:
- uploaded image
- title
- description
- region
- city
- parent category
- category
- param_1, param_2, param_3
- user type
- price
- item sequence number

### Preprocessing
In [inference.py](inference.py):
- categorical features are encoded using training-time label encoders
- numeric features are cleaned and transformed using log scaling and standardization
- text is embedded using multilingual sentence-transformer embeddings
- images are embedded using CLIP image encoder

### Model architecture
The `MMModel` class is a neural network that:
- embeds categorical variables into dense vectors
- concatenates numeric, text, and image features
- passes the fused vector through dense layers with batch normalization and dropout
- produces a single output as the predicted deal probability

The project code uses the following feature categories:
- `CAT_COLS = ['region', 'city', 'parent_category_name', 'category_name', 'param_1', 'param_2', 'param_3', 'user_type']`
- `NUM_COLS = ['price', 'item_seq_number']`

---

## Setup and installation

### Prerequisites
- Python 3.10+
- pip
- optional GPU for faster inference, though CPU works as fallback
- internet access for downloading model weights and sentence-transformers / CLIP assets on first run

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Ensure required artifacts exist
The app expects the following files in the project directory:

```bash
ls
```

You should see entries including:
- `mm_full.pth`
- `preprocess.pkl`

If they are missing, the app cannot initialize the prediction model correctly.

---

## Running the application

From the project root:

```bash
streamlit run streamlit_app.py
```

Then open the local Streamlit URL, typically:

```text
http://localhost:8501
```

The application includes two main flows:

### Predict + Explain
- upload an ad image
- fill in title, description, price, metadata
- click the prediction button
- view:
  - deal probability score
  - rule-based critique
  - LLM critique (when configured)
  - image saliency heatmap

### Auto-optimize (Agentic)
- upload the same ad image
- click the optimization button
- the app tests candidate text/price modifications
- it keeps the best promising variant and shows:
  - score improvement
  - final title
  - final description
  - price change
  - optimization explanation

---

## LLM configuration

The app supports OpenAI-compatible providers with API keys set in the environment or in Streamlit secrets.

### Supported keys
- `GROQ_API_KEY`
- `MISTRAL_API_KEY`

### Local environment setup

```bash
export GROQ_API_KEY="your_key_here"
# or
export MISTRAL_API_KEY="your_key_here"
```

### Streamlit Cloud / deployment secrets
If deploying on Streamlit Community Cloud, add secrets in the app settings:

```toml
GROQ_API_KEY = "your_key_here"
```

If both are available, the app tries the configured provider list in order and falls back automatically.

---

## Deployment notes

This project is intentionally structured for deployment with Streamlit Community Cloud or similar lightweight hosting environments.

Recommended deployment approach:
- push repository to GitHub
- use `streamlit_app.py` as the app entry point
- configure required secrets via the platform UI
- ensure model artifacts are included in the repository or stored in the deployment environment

### Streamlit configuration
The app includes explicit compatibility handling for the common Streamlit + PyTorch startup issue:

```python
torch.classes.__path__ = []
```

This prevents a common runtime crash from the event loop initialization mismatch.

---

## Model behavior and interpretation

The predicted value is not a literal sales guarantee; it reflects the learned relationship between ad content, product signals, and historical classified-ad conversion patterns.

A high score generally means the ad appears more compelling or better aligned with likely buyer behavior. A lower score suggests the ad may need stronger pricing, clearer description, or better visual representation.

The explainability layer is useful for understanding which parts of the image are influential rather than trusting the score blindly.

---

## Example workflow

A typical use case:

1. Upload a used car ad image
2. Fill in the listing metadata for make, model, year, region, and price
3. Run prediction
4. Read the report: probability + critique + heatmap
5. If the score is weak, run auto-optimization
6. Review the optimized title/description and price strategy

This helps turn a raw listing into a more competitive ad without manually rewriting every component.

---

## Important notes

### Data assumptions
This project is designed around classified-ad data, especially listings where title, description, price, category, and image all contribute to buyer interest.

### LLM dependencies
The LLM rewriting and critique features require a valid API key and internet connectivity. If no API key is available, the core prediction and heatmap features still work.

### Model files
The model checkpoint and preprocessing artifact are required for inference. If you train or replace the model, keep `preprocess.pkl` consistent with the encoder and scaler used during training.

### Runtime expectations
- the app is designed primarily for interactive local or cloud use
- inference may take longer on CPU for large image or text processing tasks
- the optimization loop can take additional time because it evaluates several candidate variants

---

## Troubleshooting

### The app fails to start
Check that:
- all dependencies are installed
- `preprocess.pkl` exists in the root folder
- model weights are present at `mm_full.pth`
- Python version is compatible

### Missing API key error
If the app says an API key is not set:
- export the environment variable locally, or
- add it to Streamlit secrets on deployment

### Image upload or model inference issues
Verify that:
- the image file is valid
- it is in `jpg`, `jpeg`, or `png` format
- the model and scaler artifacts are not stale or mismatched

### Heatmap generation looks incorrect
The occlusion approach is approximate and depends on image size, patch size, and model sensitivity. It is intended as a visual explanation aid, not a mathematically exact segmentation method.

---

## Tech stack

- Python
- PyTorch
- Hugging Face Transformers
- SentenceTransformers
- CLIP image embeddings
- OpenAI-compatible LLM SDK
- Streamlit
- OpenCV
- Pillow
- scikit-learn
- NumPy

---

## License and use

This project is intended for research, experimentation, and practical ad-optimization workflows in real classified marketplace scenarios. If you plan to deploy it in production, verify your data privacy, model governance, and API usage policies before exposing it to external users.

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

After startup, upload an image and explore the ad prediction, explainability, and optimization features.

---

## Final note

This project represents a practical fusion of structured data modeling, multimodal deep learning, and agentic prompt-driven optimization. It is especially useful for environments where listing quality, price competitiveness, and visual appeal all matter for conversion outcomes.

If you want to improve the project further, the next natural extensions are:
- a model training notebook with dataset preprocessing
- a richer dashboard for historical ad comparisons
- A/B testing of generated ad rewrites
- better calibration of the probability score
- deployment as a Dockerized application

