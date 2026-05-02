from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import re
import math
import tensorflow as tf
from fastapi.middleware.cors import CORSMiddleware

# ==============================
# FASTAPI INIT
# ==============================
app = FastAPI(title="Phishing Detection API")

# ✅ ✅ ADD CORS (VERY IMPORTANT)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow chrome extension
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================
# LOAD FILES
# ==============================
scaler = joblib.load("scaler.pkl")
tld_encoder = joblib.load("tld_encoder.pkl")

# ==============================
# MODEL ARCHITECTURE
# ==============================
FEATURE_COUNT = 44   # ✅ UPDATED

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, BatchNormalization
from tensorflow.keras.layers import Dense, Dropout, Flatten, Multiply

input_layer = Input(shape=(FEATURE_COUNT, 1))

x = Conv1D(64, 3, activation='relu', padding='same')(input_layer)
x = BatchNormalization()(x)
x = MaxPooling1D(2)(x)

x = Conv1D(128, 3, activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = MaxPooling1D(2)(x)

attention = Dense(1, activation='tanh')(x)
attention = tf.keras.layers.Softmax(axis=1)(attention)
x = Multiply()([x, attention])

x = Flatten()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.4)(x)

x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)

output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=input_layer, outputs=output)

# ==============================
# LOAD WEIGHTS
# ==============================
model.load_weights("model.weights.h5")
print("✅ Model loaded")

# ==============================
# FASTAPI
# ==============================
app = FastAPI(title="Phishing Detection API")

class URLRequest(BaseModel):
    url: str

# ==============================
# FEATURE EXTRACTION
# ==============================
def extract_features(url):
    domain_age_days = 0
    domain_validity_days = 0

    parsed = urlparse(url)
    domain = parsed.netloc if parsed.netloc else urlparse("http://" + url).netloc
    clean_domain = domain.split(":")[0]

    # DOMAIN
    domain_length = len(clean_domain)
    subdomain_count = clean_domain.count('.') - 1 if clean_domain.count('.') > 0 else 0
    has_ip = 1 if re.match(r"\d+\.\d+\.\d+\.\d+", clean_domain) else 0
    has_port = 1 if ":" in domain else 0

    suspicious_tlds = {'ru','tk','ml','ga','cf','gq'}
    tld = clean_domain.split('.')[-1] if '.' in clean_domain else ""
    has_suspicious_tld = 1 if tld in suspicious_tlds else 0

    def entropy(s):
        prob = [float(s.count(c))/len(s) for c in set(s)]
        return -sum([p * math.log2(p) for p in prob]) if len(s)>0 else 0

    domain_entropy = entropy(clean_domain)

    # LEXICAL
    url_length = len(url)
    num_dots = url.count('.')
    num_hyphens = url.count('-')
    num_underscore = url.count('_')
    num_slashes = url.count('/')
    num_questionmarks = url.count('?')
    num_equals = url.count('=')
    num_at = url.count('@')

    num_digits = sum(c.isdigit() for c in url)
    num_letters = sum(c.isalpha() for c in url)
    num_special_chars = len(re.findall(r"[^\w]", url))

    has_https = 1 if "https" in url else 0
    has_http = 1 if "http" in url else 0
    has_www = 1 if "www" in url else 0

    # KEYWORDS
    keywords = [
        "login","verify","update","secure","account",
        "bank","paypal","signin","confirm","password",
        "security","ebay","webscr","billing","service"
    ]
    keyword_features = [1 if k in url.lower() else 0 for k in keywords]

    # HTML FEATURES
    try:
        response = requests.get(url, timeout=3, headers={"User-Agent": "Mozilla/5.0"})
        html = response.text
        soup = BeautifulSoup(html, "html.parser")

        num_forms = len(soup.find_all("form"))
        num_iframes = len(soup.find_all("iframe"))
        has_password = 1 if soup.find("input", {"type": "password"}) else 0

        links = soup.find_all("a", href=True)
        external_links = sum(1 for link in links if clean_domain not in link['href'])

        has_eval = 1 if "eval(" in html else 0
        has_onmouseover = 1 if "onmouseover" in html else 0

    except:
        num_forms = 0
        num_iframes = 0
        has_password = 0
        external_links = 0
        has_eval = 0
        has_onmouseover = 0

    
    try:
        tld_encoded = tld_encoder.transform([tld])[0]
    except:
        tld_encoded = 0

    # FINAL FEATURES (NO FAKE DATA)
    features = [
        domain_length, subdomain_count, has_ip, has_port,
        has_suspicious_tld, domain_entropy,
        url_length, num_dots, num_hyphens, domain_age_days,          # ✅ ADD BACK
        domain_validity_days, num_underscore,
        num_slashes, num_questionmarks, num_equals, num_at,
        num_digits, num_letters, num_special_chars,
        has_https, has_http, has_www
    ] + keyword_features + [
        tld_encoded,
        num_forms, num_iframes, has_password,
        external_links, has_eval, has_onmouseover
    ]

    return np.array(features).reshape(1, -1)


@app.post("/predict")
def predict(data: URLRequest):

    features = extract_features(data.url)

    features_scaled = scaler.transform(features)
    features_cnn = np.expand_dims(features_scaled, axis=2)

    prob = model.predict(features_cnn)[0][0]

    # --- keyword boost (very important) ---
    keywords = ["login","verify","secure","bank","account","update","paypal"]
    if any(k in data.url.lower() for k in keywords):
        prob += 0.2

    # --- clamp value ---
    prob = min(prob, 1.0)

    # --- final decision ---
    if prob > 0.65:
        prediction = "Phishing"
    elif prob < 0.35:
        prediction = "Legitimate"
    else:
        prediction = "Legitimate"   # safer side

    return {
        "url": data.url,
        "prediction": prediction,
        "confidence": round(float(prob), 3)
    }