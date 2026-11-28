# Does Indian Media Attention Follow Real-World Severity?

TL;DR: Times of India headline share for air pollution, water crisis, and farmer distress vs. cricket and Bollywood, 2001-2020. COVID displaced other topics in 2020. City pollution coverage tracks AQI weakly; Delhi gets more coverage than peers.

## Headline findings
1. Trend: see results.json q1.
2. City bias: see results.json q2.
3. COVID displacement: see results.json q3.

## Method
Keyword tagging on headline text (src/tagging.py). Severity = city mean AQI. Attention = supplement share and mention rate.

## Limitations
- Keyword tagging only; spot checks not full precision.
- TOI only, urban-skewed.
- AQI unbalanced panel, CPCB monitor-based.
- ~20 cities, no population normalization.
- Severity only for air pollution.
- Only to 2020-06-30.

## Reproduce
pip install -r requirements.txt
python run_all.py
streamlit run app.py

## Data sources
Times of India headlines (Harvard Dataverse, Kulkarni 2020, doi 10.7910/DVN/DPQMQH). CPCB AQI via Kaggle.

## License
MIT for code. Data: CC0 headlines; AQI per Kaggle page.
EOF