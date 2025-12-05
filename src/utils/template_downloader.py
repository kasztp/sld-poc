import os
import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# Configuration
URL = "https://symbols.radicasoftware.com/229/single-line-symbols"
OUTPUT_DIR = "/Users/kasztp/Projects/sld-poc/templates"

# --- Functions ---

def clean_filename(text):
    """
    Removes characters that are invalid in filenames (like / \ : * ? " < > |).
    """
    # Replace invalid characters with an underscore
    cleaned = re.sub(r'[\\/*?:"<>|]', '_', text)
    # Remove leading/trailing whitespace
    return cleaned.strip()

def download_symbols():
    # 1. Create Output Directory
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created folder: {OUTPUT_DIR}")

    # 2. Fetch the Webpage
    print(f"Fetching page: {URL} ...")
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
    
    try:
        response = requests.get(URL, headers=headers)
        response.raise_for_status()
    except Exception as e:
        print(f"Error fetching page: {e}")
        return

    # 3. Parse HTML
    soup = BeautifulSoup(response.text, 'html.parser')

    # 4. Find all symbol containers
    # Based on your snippet, the relevant container is likely <div class="Info.cls">
    # We look for all divs containing "Info" in their class to be robust
    containers = soup.find_all('div', class_=lambda c: c and 'Info' in c)
    
    print(f"Found {len(containers)} potential symbol blocks.")

    count = 0
    for container in containers:
        try:
            # --- STEP A: Get the Name from <h2> ---
            h2_tag = container.find('h2')
            if not h2_tag:
                continue # Skip if no header found

            raw_name = h2_tag.get_text(strip=True)
            filename = clean_filename(raw_name)

            # --- STEP B: Get the PNG Link ---
            # Look for an <a> tag inside this specific container where the text is "PNG"
            # or the href ends with .png
            png_link = container.find('a', string="PNG")
            
            # Fallback: if text isn't exactly "PNG", look for href ending in .png
            if not png_link:
                png_link = container.find('a', href=lambda h: h and h.endswith('.png'))

            if not png_link:
                print(f"Skipping '{filename}': No PNG link found.")
                continue

            # Extract the URL
            img_url = png_link['href']

            # --- STEP C: Download ---
            # Define full path
            file_path = os.path.join(OUTPUT_DIR, f"{filename}.png")
            
            print(f"Downloading: {filename} ...")
            
            img_data = requests.get(img_url, headers=headers).content
            
            with open(file_path, 'wb') as f:
                f.write(img_data)
            
            count += 1

        except Exception as e:
            print(f"Error processing a symbol: {e}")

    print(f"\nSuccess! Downloaded {count} symbols to '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    download_symbols()