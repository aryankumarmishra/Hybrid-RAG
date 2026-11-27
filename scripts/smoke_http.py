"""Verify a running demo, including original evidence and downloadable reports."""

import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    api = f"{base}/api/v1"

    def fetch(url, data=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(url, data=body, headers={"Content-Type": "application/json"} if body else {})
        with urlopen(request, timeout=50) as response:
            return response.read()

    assert b"Hybrid RAG" in fetch(base)
    assert json.loads(fetch(f"{api}/health/ready"))["status"] == "ready"
    assert json.loads(fetch(f"{api}/overview"))["documents"] == 8
    query = {"query": "How long are daily database snapshots retained?", "top_k": 5, "rerank": True}
    rankings = json.loads(fetch(f"{api}/compare", query))
    assert len(rankings) == 4 and all(row["hits"] for row in rankings)
    text = fetch(f"{api}/answer/stream", query)
    assert b"event: result" in text and b"35 days" in text
    answer = json.loads(fetch(f"{api}/answer", query))
    claim = answer["claims"][0]
    source = json.loads(fetch(f"{api}/sources/{claim['chunk_id']}"))
    assert "35 days" in claim["text"] and claim["quote"] in source["text"]
    assert b"question_id" in fetch(f"{api}/reports/scifact-test-60/download/csv")
    try:
        fetch(f"{api}/evaluations", {})
    except HTTPError as error:
        assert error.code == 403
    else:
        raise AssertionError("Public evaluation execution should be restricted.")
    print(
        "Demo, readiness, four strategies, SSE, source text, report export and access restrictions verified."
    )


if __name__ == "__main__":
    main()
