import requests
from bs4 import BeautifulSoup
import re

# SHL type code mapping
TYPE_MAP = {
    'A': 'Ability & Aptitude',
    'B': 'Biodata & Situational Judgement',
    'C': 'Competencies',
    'D': 'Development & 360',
    'E': 'Assessment Exercises',
    'K': 'Knowledge & Skills',
    'P': 'Personality & Behavior',
    'S': 'Simulations'
}

CATALOG_URL = 'https://www.shl.com/products/product-catalog/'

# Scrape the product catalog for assessment names and type codes
def fetch_shl_types():
    resp = requests.get(CATALOG_URL)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, 'html.parser')
    results = {}
    # Find all rows with assessment info (may need to adjust selector)
    for row in soup.find_all('tr'):
        cols = row.find_all('td')
        if len(cols) >= 2:
            name = cols[0].get_text(strip=True)
            # Find type codes (e.g., 'A K P')
            type_codes = re.findall(r'[ABCDKEPS]', row.get_text())
            types = [TYPE_MAP.get(code, code) for code in type_codes]
            if name and types:
                results[name] = types
    return results

if __name__ == '__main__':
    import json
    assessments = fetch_shl_types()
    with open('shl_types.json', 'w', encoding='utf-8') as f:
        json.dump(assessments, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(assessments)} assessment types to shl_types.json")
