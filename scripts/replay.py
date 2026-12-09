"""Send one person's days to a running service, one night at a time, and print the result.

Usage:
    python scripts/replay.py --url http://localhost:8000 --file examples/test_participant.json
"""

from __future__ import annotations

import argparse
import json
import urllib.request


def post(url: str, payload: dict) -> list[dict]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--file", required=True)
    ap.add_argument("--user", default=None)
    ap.add_argument("--expect-alert", action="store_true")
    args = ap.parse_args()

    data = json.loads(open(args.file).read())
    user = args.user or data["participant"]
    alerts = []
    for day in data["days"]:
        (res,) = post(f"{args.url}/v1/users/{user}/summaries", {"days": [day]})
        if res["alert"]:
            alerts.append(res["date"])
            print(f"{res['date']}  ALERT  score={res['score']:.2f}  threshold={res['threshold']:.2f}")
    print(f"{len(data['days'])} days sent, {len(alerts)} alert nights")
    if "event_date" in data:
        print(f"reported event date (symptom onset or test): {data['event_date']}")
    if args.expect_alert and not alerts:
        raise SystemExit("expected at least one alert")


if __name__ == "__main__":
    main()
