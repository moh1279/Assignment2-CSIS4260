import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from transformers import pipeline
from textblob import TextBlob
headers = {
    "User-Agent": "Mozilla/5.0"
}

articles = []
url = "https://www.cbc.ca/news"

response = requests.get(url, headers=headers)
soup = BeautifulSoup(response.text, "html.parser")

links = soup.find_all("a", href=True)

for link in links:
    href = link["href"]

    if "/news/" in href and len(articles) < 50:
        try:
            time.sleep(1)

            article_page = requests.get(href, headers=headers)
            article_soup = BeautifulSoup(article_page.text, "html.parser")

            title_tag = article_soup.find("h1")
            paragraphs = article_soup.find_all("p")

            if title_tag and paragraphs:
                articles.append({
                    "title": title_tag.get_text(),
                    "text": " ".join([p.get_text() for p in paragraphs])
                })

                print(f"Collected: {len(articles)}")

        except:
            continue

# STEP 5: Save
df = pd.DataFrame(articles)
df.to_csv("articles.csv", index=False)

# STEP 7: Load model
summarizer = pipeline("text-generation", model="gpt2")

# STEP 8: Analysis
results = []

for index, row in df.iterrows():
    text = row["text"][:1000]

    try:
       summary = summarizer(text, max_length=50)[0]['generated_text']
    except:
        summary = "Error"

    sentiment = TextBlob(text).sentiment.polarity

    results.append({
        "Title": row["title"],
        "Summary": summary,
        "Score": sentiment
    })

# STEP 9: Save final
final_df = pd.DataFrame(results)
final_df.to_csv("analysis.csv", index=False)

print("✅ DONE")