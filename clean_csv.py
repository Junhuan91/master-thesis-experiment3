import pandas as pd
import re

df = pd.read_csv("phq8_enhanced_more_natural.csv",encoding='latin-1')

def clean_field(text):
    if pd.isna(text):
        return text
    text = re.sub(r'\d+\s*\|\s*', '', text)
    text = text.replace('\n', ';').replace('\r', '')
    text = re.sub(r';\s*;', ';', text)
    text = text.strip().strip(';')
    return text

cols_to_clean = ['natural_language_patterns',
                 'functional_impact_examples',
                 'severity_indicators',
                 'denial_patterns']

for col in cols_to_clean:
    if col in df.columns:
        df[col] = df[col].apply(clean_field)

df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))

df.to_csv("phq8_enhanced_clean.csv", index=False, encoding='utf-8')
print("清洗完成！")
