from SPARQLWrapper import SPARQLWrapper, JSON
import csv

def get_tourist_attractions(limit=5000):
    sparql = SPARQLWrapper(
        "https://query.wikidata.org/sparql",
        agent="TouristAttractionFetcher/1.0 (contact@youremail.com)"
    )
    sparql.setQuery(f"""
        SELECT ?itemLabel WHERE {{
          ?item wdt:P31/wdt:P279* wd:Q570116 .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        LIMIT {limit}
    """)
    sparql.setReturnFormat(JSON)
    results = sparql.query().convert()
    return [entry["itemLabel"]["value"]
            for entry in results["results"]["bindings"]]

def filter_by_wordcount(names, max_words=3):
    return [name for name in names if len(name.split()) <= max_words]

if __name__ == "__main__":
    # 1. 取得所有景點名稱
    all_names = get_tourist_attractions(limit=150000)
    # 2. 篩選 ≤3 個詞的
    filtered = filter_by_wordcount(all_names, max_words=3)
    print(f"共抓到 {len(filtered)} 個詞數 ≤3 的景點，正在寫入 CSV…")

    # 3. 將結果寫入 CSV
    csv_path = "tourist_attractions.csv"
    with open(csv_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # 寫入表頭
        writer.writerow(["name"])
        # 寫入每一列
        for name in filtered:
            writer.writerow([name])

    print(f"完成！CSV 已儲存為：{csv_path}")
