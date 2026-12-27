"""LangSmith analytics and reporting service."""

from __future__ import annotations

import csv
import io
import logging
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from langsmith import Client as LangSmithClient

from ..core.config import Settings

logger = logging.getLogger(__name__)


def _parse_time_range(time_range: str) -> datetime | None:
    now = datetime.utcnow()
    if time_range == "24h":
        return now - timedelta(hours=24)
    if time_range == "7d":
        return now - timedelta(days=7)
    if time_range == "30d":
        return now - timedelta(days=30)
    return None


class AnalyticsService:
    """Queries LangSmith runs and feedback for the Analytics dashboard."""

    def __init__(self, settings: Settings, client: LangSmithClient | None = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self) -> LangSmithClient | None:
        if not self.settings.langsmith_tracing:
            return None
        if self._client is not None:
            return self._client
        try:
            return LangSmithClient()
        except Exception as exc:
            logger.warning("Failed to initialize LangSmith client: %s", exc)
            return None

    def _list_runs(self, client: LangSmithClient, *, limit: int, time_range: str) -> list[Any]:
        kwargs: dict[str, Any] = {
            "project_name": self.settings.langsmith_project,
            "execution_order": 1,
            "limit": limit,
        }
        start_time = _parse_time_range(time_range)
        if start_time:
            kwargs["start_time"] = start_time
        return list(client.list_runs(**kwargs))

    def get_recent_runs(self, limit: int = 15, time_range: str = "7d") -> list[dict]:
        client = self._get_client()
        if not client:
            return []
        try:
            runs = self._list_runs(client, limit=limit, time_range=time_range)
            results: list[dict] = []
            for run in runs:
                raw = run.inputs.get("question", str(run.inputs)) if run.inputs else "Unknown"
                latency_ms = (
                    int((run.end_time - run.start_time).total_seconds() * 1000)
                    if run.start_time and run.end_time
                    else 0
                )
                feedback_score = "None"
                if run.feedback_stats and "user_score" in run.feedback_stats:
                    score_stats = run.feedback_stats.get("user_score", {})
                    if "avg" in score_stats:
                        feedback_score = "👍" if score_stats["avg"] >= 0.5 else "👎"
                results.append(
                    {
                        "id": str(run.id),
                        "name": run.name,
                        "time": run.start_time.strftime("%Y-%m-%d %H:%M:%S") if run.start_time else "Unknown",
                        "question": str(raw)[:50],
                        "latency_ms": latency_ms,
                        "feedback": feedback_score,
                        "status": run.status,
                    }
                )
            return results
        except Exception as exc:
            logger.warning("Error fetching recent runs: %s", exc)
            return []

    def get_feedback_summary(self, time_range: str = "7d") -> dict[str, int]:
        client = self._get_client()
        if not client:
            return {"up": 0, "down": 0, "total": 0}
        try:
            project_id = client.read_project(project_name=self.settings.langsmith_project).id
            feedbacks = list(client.list_feedback(project_ids=[project_id], limit=100))
            up = sum(1 for f in feedbacks if f.key == "user_score" and f.score is not None and f.score >= 0.5)
            down = sum(1 for f in feedbacks if f.key == "user_score" and f.score is not None and f.score < 0.5)
            return {"up": up, "down": down, "total": up + down}
        except Exception as exc:
            logger.warning("Error fetching feedback summary: %s", exc)
            return {"up": 0, "down": 0, "total": 0}

    def get_latency_stats(self, time_range: str = "7d") -> dict[str, int]:
        client = self._get_client()
        if not client:
            return {"avg_ms": 0}
        try:
            runs = self._list_runs(client, limit=50, time_range=time_range)
            latencies = [
                (run.end_time - run.start_time).total_seconds() * 1000
                for run in runs
                if run.start_time and run.end_time
            ]
            return {"avg_ms": int(sum(latencies) / len(latencies)) if latencies else 0}
        except Exception as exc:
            logger.warning("Error fetching latency stats: %s", exc)
            return {"avg_ms": 0}

    def get_top_queries(self, limit: int = 10, time_range: str = "7d") -> list[dict]:
        client = self._get_client()
        if not client:
            return []
        try:
            runs = self._list_runs(client, limit=100, time_range=time_range)
            queries: list[str] = []
            latencies_by_query: dict[str, list[int]] = {}
            for run in runs:
                if not run.inputs:
                    continue
                question = str(run.inputs.get("question", ""))
                if len(question) <= 5:
                    continue
                queries.append(question)
                if run.start_time and run.end_time:
                    ms = int((run.end_time - run.start_time).total_seconds() * 1000)
                    latencies_by_query.setdefault(question, []).append(ms)
            counter = Counter(queries)
            return [
                {
                    "question": question[:60],
                    "count": count,
                    "avg_latency_ms": (
                        sum(latencies_by_query[question]) // len(latencies_by_query[question])
                        if question in latencies_by_query
                        else 0
                    ),
                }
                for question, count in counter.most_common(limit)
            ]
        except Exception as exc:
            logger.warning("Error fetching top queries: %s", exc)
            return []

    def get_latency_timeseries(self, time_range: str = "7d") -> list[dict]:
        client = self._get_client()
        if not client:
            return []
        try:
            runs = self._list_runs(client, limit=200, time_range=time_range)
            daily: dict[str, list[int]] = {}
            for run in runs:
                if run.start_time and run.end_time:
                    day = run.start_time.strftime("%Y-%m-%d")
                    ms = int((run.end_time - run.start_time).total_seconds() * 1000)
                    daily.setdefault(day, []).append(ms)
            return [
                {"date": day, "avg_ms": sum(daily[day]) // len(daily[day]), "count": len(daily[day])}
                for day in sorted(daily)
            ]
        except Exception as exc:
            logger.warning("Error fetching latency timeseries: %s", exc)
            return []

    def get_feedback_timeseries(self, time_range: str = "7d") -> list[dict]:
        client = self._get_client()
        if not client:
            return []
        try:
            runs = self._list_runs(client, limit=200, time_range=time_range)
            daily: dict[str, dict[str, Any]] = {}
            for run in runs:
                if not run.start_time:
                    continue
                day = run.start_time.strftime("%Y-%m-%d")
                bucket = daily.setdefault(day, {"date": day, "up": 0, "down": 0, "total": 0})
                if run.feedback_stats and "user_score" in run.feedback_stats:
                    score_stats = run.feedback_stats.get("user_score", {})
                    if "avg" in score_stats:
                        key = "up" if score_stats["avg"] >= 0.5 else "down"
                        bucket[key] += 1
                        bucket["total"] += 1
            return [daily[d] for d in sorted(daily)]
        except Exception as exc:
            logger.warning("Error fetching feedback timeseries: %s", exc)
            return []

    def export_runs_csv(self, time_range: str = "7d", limit: int = 200) -> str:
        runs = self.get_recent_runs(limit=limit, time_range=time_range)
        if not runs:
            return "No data available."
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=["time", "question", "latency_ms", "feedback", "status"])
        writer.writeheader()
        for r in runs:
            writer.writerow({k: r[k] for k in ("time", "question", "latency_ms", "feedback", "status")})
        return output.getvalue()


def get_recent_runs(settings: Settings, limit: int = 15, time_range: str = "7d") -> list[dict]:
    return AnalyticsService(settings).get_recent_runs(limit=limit, time_range=time_range)


def get_feedback_summary(settings: Settings, time_range: str = "7d") -> dict:
    return AnalyticsService(settings).get_feedback_summary(time_range=time_range)


def get_latency_stats(settings: Settings, time_range: str = "7d") -> dict:
    return AnalyticsService(settings).get_latency_stats(time_range=time_range)


def get_top_queries(settings: Settings, limit: int = 10, time_range: str = "7d") -> list[dict]:
    return AnalyticsService(settings).get_top_queries(limit=limit, time_range=time_range)


def get_latency_timeseries(settings: Settings, time_range: str = "7d") -> list[dict]:
    return AnalyticsService(settings).get_latency_timeseries(time_range=time_range)


def get_feedback_timeseries(settings: Settings, time_range: str = "7d") -> list[dict]:
    return AnalyticsService(settings).get_feedback_timeseries(time_range=time_range)


def export_runs_csv(settings: Settings, time_range: str = "7d", limit: int = 200) -> str:
    return AnalyticsService(settings).export_runs_csv(time_range=time_range, limit=limit)
