import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
APP_DATA = ROOT / "app_data"

RNG = np.random.default_rng(42)

COL_DATE = "publish_date"
COL_CAT = "headline_category"
COL_TEXT = "headline_text"

DEDUPE = False

SAMPLE = False
SAMPLE_FRAC = 1.0

CITY_ALIASES = {
 "Ahmedabad": {"category_slugs": ["ahmedabad"], "text_patterns": ["ahmedabad"]},
 "Aizawl": {"category_slugs": ["aizawl"], "text_patterns": ["aizawl"]},
 "Amaravati": {"category_slugs": ["amaravati"], "text_patterns": ["amaravati"]},
 "Amritsar": {"category_slugs": ["amritsar"], "text_patterns": ["amritsar"]},
 "Bengaluru": {"category_slugs": ["bengaluru", "bangalore"], "text_patterns": ["bengaluru", "bangalore", "bengalooru"]},
 "Bhopal": {"category_slugs": ["bhopal"], "text_patterns": ["bhopal"]},
 "Brajrajnagar": {"category_slugs": [], "text_patterns": ["brajrajnagar"]},
 "Chandigarh": {"category_slugs": ["chandigarh"], "text_patterns": ["chandigarh"]},
 "Chennai": {"category_slugs": ["chennai", "madras"], "text_patterns": ["chennai", "madras"]},
 "Coimbatore": {"category_slugs": ["coimbatore"], "text_patterns": ["coimbatore"]},
 "Delhi": {"category_slugs": ["delhi"], "text_patterns": ["delhi", "new delhi"]},
 "Ernakulam": {"category_slugs": ["kochi", "cochin"], "text_patterns": ["ernakulam"]},
 "Gurugram": {"category_slugs": ["gurgaon", "gurugram"], "text_patterns": ["gurugram", "gurgaon"]},
 "Guwahati": {"category_slugs": ["guwahati"], "text_patterns": ["guwahati"]},
 "Hyderabad": {"category_slugs": ["hyderabad"], "text_patterns": ["hyderabad"]},
 "Jaipur": {"category_slugs": ["jaipur"], "text_patterns": ["jaipur"]},
 "Jorapokhar": {"category_slugs": [], "text_patterns": ["jorapokhar"]},
 "Kochi": {"category_slugs": ["kochi", "cochin"], "text_patterns": ["kochi", "cochin"]},
 "Kolkata": {"category_slugs": ["kolkata", "calcutta"], "text_patterns": ["kolkata", "calcutta"]},
 "Lucknow": {"category_slugs": ["lucknow"], "text_patterns": ["lucknow"]},
 "Mumbai": {"category_slugs": ["mumbai", "bombay"], "text_patterns": ["mumbai", "bombay"]},
 "Patna": {"category_slugs": ["patna"], "text_patterns": ["patna"]},
 "Shillong": {"category_slugs": [], "text_patterns": ["shillong"]},
 "Talcher": {"category_slugs": [], "text_patterns": ["talcher"]},
 "Thiruvananthapuram": {"category_slugs": ["thiruvananthapuram", "trivandrum"], "text_patterns": ["thiruvananthapuram", "trivandrum"]},
 "Visakhapatnam": {"category_slugs": ["visakhapatnam", "vizag"], "text_patterns": ["visakhapatnam", "vizag"]},
}
