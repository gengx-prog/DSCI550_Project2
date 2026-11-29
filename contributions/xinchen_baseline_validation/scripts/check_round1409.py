"""Verify Xinchen's two round-1409 receipts, CSVs and scores using public read-only queries."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


ENDPOINT = "https://api-tournament.numer.ai/"
SLOTS = {
    "JACKIE_GENG_BASELINE": "c924ed83-f808-447c-ab3f-a2208dd15546",
    "JACKIE_GENG": "957368db-a58c-4bd3-b63c-c32fe6b8f120",
}
QUERY = """query Verify($id:ID!){
  v2RoundModelPerformances(modelId:$id,tournament:8,submittedOnly:true){
    roundNumber submissionId roundDataDatestamp tickersAcceptedCount tickersSubmittedCount
    roundResolved allSubmissionScores{day date value submissionId}
  }
}"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(project):
    archive = project / "output/paired_frozen_round1409"
    live = project / "data/live/v6.0/round1409"
    manifest = read(archive / "manifest.json")
    receipts = read(archive / "submission_receipts.json")
    assert receipts["round"] == manifest["round"] == 1409
    assert receipts["tournament"] == 8 and set(receipts["models"]) == set(SLOTS)
    assert manifest["source_round"] == 1404 and manifest["recipe"] == "trailing_tree_25"
    assert digest(live / "download_manifest.json") == manifest["live_manifest_sha256"]
    for filename, expected in manifest["live_sha256"].items():
        assert digest(live / filename) == expected
    universe = pd.read_parquet(live / "live.parquet", columns=["date", "numerai_ticker"])
    assert len(universe) == manifest["rows"] and universe.numerai_ticker.is_unique
    assert pd.to_datetime(universe.date).dt.strftime("%Y-%m-%d").eq(manifest["feature_date"]).all()
    entries = []
    for slot, model_id in SLOTS.items():
        receipt, file = receipts["models"][slot], manifest["files"][slot]
        assert receipt["filename"] == file["filename"]
        path = archive / file["filename"]
        file_hash = digest(path)
        assert file_hash == receipt["sha256"] == file["sha256"]
        frame = pd.read_csv(path, float_precision="round_trip")
        assert list(frame.columns) == ["numerai_ticker", "prediction"]
        assert frame.numerai_ticker.tolist() == universe.numerai_ticker.tolist()
        assert np.isfinite(frame.prediction).all() and frame.prediction.between(0, 1).all()
        assert frame.prediction.nunique() == file["distinct_predictions"]
        assert np.array_equal(frame.prediction, frame.prediction.rank(method="average", pct=True))
        response = requests.post(ENDPOINT, json={"query": QUERY, "variables": {"id": model_id}}, timeout=30)
        response.raise_for_status()
        payload = response.json()
        if payload.get("errors"):
            raise ValueError(payload["errors"])
        record, = [r for r in payload["data"]["v2RoundModelPerformances"] if r["roundNumber"] == 1409]
        for key in ["submissionId", "tickersAcceptedCount", "tickersSubmittedCount", "roundDataDatestamp"]:
            assert record[key] == receipt[key]
        assert len(frame) == record["tickersAcceptedCount"] == record["tickersSubmittedCount"]
        assert record["roundDataDatestamp"] == int(manifest["feature_date"].replace("-", ""))
        scores = record["allSubmissionScores"]
        assert all(s["submissionId"] == record["submissionId"] for s in scores)
        scored = [s for s in scores if s["value"] is not None]
        entries.append(dict(model=slot, model_id=model_id, submission_id=record["submissionId"],
                            timing_shown_on_archived_receipt=receipt["official_file_evidence"],
                            receipt_verified_utc=receipt["verified_at_utc"], filename=path.name,
                            csv_sha256=file_hash, rows=len(frame), unique_tickers=frame.numerai_ticker.nunique(),
                            distinct_predictions=frame.prediction.nunique(), submitted=record["tickersSubmittedCount"],
                            accepted=record["tickersAcceptedCount"], round_resolved=record["roundResolved"],
                            public_score_entries=len(scores), public_non_null_scores=len(scored),
                            latest_scoring_day=max((s["day"] for s in scored if s["day"] is not None), default=None)))
    return dict(round=1409, tournament="Numerai Classic v6.0 (8)", feature_date=manifest["feature_date"],
                frozen_weights_from_round=1404, live_input_sha256=manifest["live_sha256"]["live.parquet"],
                generation_manifest_sha256=digest(archive / "manifest.json"),
                receipt_archive_sha256=digest(archive / "submission_receipts.json"),
                local_checks="CSV bytes match the generation manifest and the archived receipt. The two CSVs have the official live ticker order and finite within-date average percentile ranks.",
                online_checks="Public model records match the archived submission IDs, feature date and submitted/accepted counts. On-time status comes from the archived website receipt.",
                public_endpoint=ENDPOINT, public_checked_utc=datetime.now(timezone.utc).isoformat(), slots=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evidence = verify(args.project.resolve())
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
