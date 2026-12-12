import os
import time
import json
from pathlib import Path

import requests
from scipy import stats

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    rows = []
    page = 1

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }
    while True:
        failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                delay = 2 ** failures

            else:
                status = response.status_code

                if status == 200:
                    break

                if status in (400, 401):
                    raise RuntimeError(f"HTTP {status}")

                if status == 429:
                    stats["rate_limited_429"] += 1

                    retry_after = response.headers.get("Retry-After")

                    delay = (
                        float(retry_after)
                        if retry_after is not None
                        else 2 ** failures
                    )

                else:
                    raise RuntimeError(f"Unexpected HTTP {status}")

            failures += 1

            if failures >= 5:
                raise RuntimeError(
                    f"Maximum consecutive failures reached on page {page}"
                )

            stats["simulated_wait_seconds"] += delay
            sleep(delay)

        batch = response.json()

        if not batch:
            break

        rows.extend(batch)

        stats["pages_with_data"] += 1
        stats["raw_rows_fetched"] += len(batch)

        page += 1
    
    unique_rows = []
    seen = set()
    for row in rows:
        ticket_id = row["ticket_id"]
        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = (
        stats["raw_rows_fetched"] - stats["unique_tickets"]
    )
    return unique_rows, stats

class UnauthenticatedAPI(MockTicketAPI):

    def get(self, page=1, per_page=50, headers=None):
        return super().get(
            page=page,
            per_page=per_page,
            headers=None
        )


def test_auth_failure():
    api = UnauthenticatedAPI()

    try:
        fetch_all(api, sleep=lambda s: None)

    except RuntimeError as error:
        status = int(str(error).split()[-1])

    return {
            "auth_failure_status": status,
            "auth_failure_retried": api.calls > 1
        }

    raise AssertionError("Expected authentication failure")


def main():
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None
    )

    stats.update(test_auth_failure())

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "ingest_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4)

    print(json.dumps(stats, indent=4))
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
