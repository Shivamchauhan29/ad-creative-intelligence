import io, zipfile, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

CAT_COLS = ['region','city','parent_category_name','category_name',
            'param_1','param_2','param_3','user_type']
NUM_COLS = ['price','item_seq_number']


class MMModel(nn.Module):
    def __init__(self, cat_dims, n_numeric=2, emb_dim=32,
                 txt_dim=384, img_dim=512, dropout=0.3,
                 use_text=True, use_img=True):
        super().__init__()
        self.use_text = use_text
        self.use_img  = use_img
        self.cat_embs = nn.ModuleList([nn.Embedding(d, emb_dim) for d in cat_dims])
        fusion_dim = len(cat_dims)*emb_dim + n_numeric
        if use_text:
            self.txt_proj = nn.Sequential(nn.Linear(txt_dim,128), nn.ReLU(), nn.Dropout(dropout))
            fusion_dim += 128
        if use_img:
            self.img_proj = nn.Sequential(nn.Linear(img_dim,128), nn.ReLU(), nn.Dropout(dropout))
            fusion_dim += 128
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    def forward(self, cat, num, txt, img, drop_text=False, drop_img=False):
        cat_emb = torch.cat([e(cat[:,i]) for i,e in enumerate(self.cat_embs)], dim=-1)
        parts = [cat_emb, num]
        if self.use_text:
            t = self.txt_proj(txt)
            if drop_text: t = torch.zeros_like(t)
            parts.append(t)
        if self.use_img:
            v = self.img_proj(img)
            if drop_img: v = torch.zeros_like(v)
            parts.append(v)
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


_CLIP = None
_MULTILING = None

def get_clip():
    global _CLIP
    if _CLIP is None:
        m = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(DEVICE).eval()
        p = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
        _CLIP = (m, p)
    return _CLIP

def get_multilingual():
    global _MULTILING
    if _MULTILING is None:
        from sentence_transformers import SentenceTransformer
        _MULTILING = SentenceTransformer(
            'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
            device=DEVICE
        )
    return _MULTILING

def embed_text(text):
    st = get_multilingual()
    e = st.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    return torch.tensor(e, dtype=torch.float32).to(DEVICE)

def embed_image(pil_img):
    m, p = get_clip()
    inp = p(images=pil_img, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        out = m.get_image_features(**inp)
        if not isinstance(out, torch.Tensor):
            v = m.vision_model(pixel_values=inp['pixel_values']).pooler_output
            out = m.visual_projection(v)
        out = out / out.norm(dim=-1, keepdim=True)
    return out


# ---------- numeric safety helpers ----------
def _safe_float(v, default=0.0):
    """Return a finite float, else default. Handles NaN, None, negative."""
    try:
        f = float(v)
        if not np.isfinite(f):
            return default
        return f
    except (TypeError, ValueError):
        return default

def _prep_numeric(price, seq, scaler):
    """Reproduce training-time preprocessing: clamp → log1p → scale."""
    p = max(_safe_float(price, 0.0), 0.0)     # Avito can have negative "prices"
    s = max(_safe_float(seq,   1.0), 1.0)
    p_l = np.log1p(p)
    s_l = np.log1p(s)
    arr = np.array([[p_l, s_l]], dtype=np.float64)
    # silence the "feature names" warning by matching the scaler's expected shape
    try:
        return scaler.transform(arr)
    except Exception:
        # final fallback: manual standardization if scaler is broken
        mean = getattr(scaler, 'mean_', np.zeros(2))
        scale = getattr(scaler, 'scale_', np.ones(2))
        return (arr - mean) / scale
# --------------------------------------------


def predict(model, pil_img, title, desc,
            region, city, pcat, cat,
            p1, p2, p3, user_type,
            price, seq, cat_encoders, scaler):
    text = (str(title or '') + ' . ' + str(desc or '')).strip()[:1500]

    txt_emb = embed_text(text)
    img_emb = embed_image(pil_img)

    row = {'region': region, 'city': city,
           'parent_category_name': pcat, 'category_name': cat,
           'param_1': p1, 'param_2': p2, 'param_3': p3, 'user_type': user_type}
    cat_vals = []
    for c in CAT_COLS:
        le = cat_encoders[c]
        v = str(row[c]) if row[c] is not None else 'missing'
        known = set(le.classes_)
        if v not in known:
            v = 'missing' if 'missing' in known else le.classes_[0]
        cat_vals.append(le.transform([v])[0])
    cat_t = torch.tensor([cat_vals], dtype=torch.long).to(DEVICE)

    num_scaled = _prep_numeric(price, seq, scaler)
    num_t = torch.tensor(num_scaled, dtype=torch.float32).to(DEVICE)

    model.eval()
    with torch.no_grad():
        pred = model(cat_t, num_t, txt_emb, img_emb).item()
    return float(pred)


def occlusion_heatmap(model, pil_img, predict_fn, patch=64, stride=64):
    img = np.array(pil_img.convert('RGB'))
    H, W, _ = img.shape

    base = predict_fn(pil_img)
    heat = np.zeros((H, W), dtype=np.float32)
    counts = np.zeros((H, W), dtype=np.float32)

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y2, x2 = min(y+patch, H), min(x+patch, W)
            occ = img.copy()
            occ[y:y2, x:x2] = 128
            p = predict_fn(Image.fromarray(occ))
            heat[y:y2, x:x2] += (base - p)
            counts[y:y2, x:x2] += 1

    heat = heat / np.maximum(counts, 1)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    heat = cv2.resize(heat, (W, H))

    hm = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 0.55, hm, 0.45, 0)
    return base, overlay, heat


def creative_critique(prob, title, desc, price):
    tips = []
    if prob < 0.05:
        tips.append("🔴 Very low predicted deal probability.")
    elif prob < 0.15:
        tips.append("🟠 Below-average score — creative can be improved.")
    elif prob < 0.30:
        tips.append("🟡 Above-average score — competitive but not outstanding.")
    else:
        tips.append("🟢 Strong predicted performance.")

    n_title = len(str(title or '').split())
    if n_title < 5:
        tips.append("• Title is very short. Add brand, model, condition, and key spec.")
    elif n_title > 15:
        tips.append("• Title may be too long. Front-load keywords.")

    n_desc = len(str(desc or '').split())
    if n_desc < 20:
        tips.append("• Description is thin. Add condition, reason for selling, delivery info.")
    elif n_desc < 60:
        tips.append("• Description could be expanded with specs and warranty info.")

    if price is None or float(price or 0) <= 0:
        tips.append("• Price is missing or zero. A clear price builds trust.")
    return "\n".join(tips)
