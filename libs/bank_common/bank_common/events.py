"""RabbitMQ helpers (topic exchange `bank.events`).

Publishing uses publisher confirms + persistent messages; consumers use durable
queues with a dead-letter queue, so an event survives a consumer that is down.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone

import pika

log = logging.getLogger("events")
EXCHANGE = "bank.events"


def _params() -> pika.URLParameters:
    url = os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672/%2F")
    params = pika.URLParameters(url)
    params.heartbeat = 30
    params.blocked_connection_timeout = 10
    params.connection_attempts = 1
    params.socket_timeout = 5
    return params


def make_event(event_type: str, payload: dict, correlation_id: str = "-", event_id: str | None = None) -> dict:
    return {
        "event_id": event_id or str(uuid.uuid4()),
        "event_type": event_type,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "correlation_id": correlation_id,
        "payload": payload,
    }


class EventPublisher:
    """Thread-safe, lazily (re)connecting publisher."""

    def __init__(self):
        self._lock = threading.Lock()
        self._conn = None
        self._ch = None

    def _ensure(self):
        if self._conn is None or self._conn.is_closed or self._ch is None or self._ch.is_closed:
            self._conn = pika.BlockingConnection(_params())
            self._ch = self._conn.channel()
            self._ch.exchange_declare(exchange=EXCHANGE, exchange_type="topic", durable=True)
            self._ch.confirm_delivery()

    def publish(self, event: dict) -> None:
        """Raises on failure so callers (e.g. the outbox) can retry later."""
        with self._lock:
            try:
                self._ensure()
                self._ch.basic_publish(
                    exchange=EXCHANGE,
                    routing_key=event["event_type"],
                    body=json.dumps(event, default=str).encode(),
                    properties=pika.BasicProperties(
                        content_type="application/json", delivery_mode=2, message_id=event["event_id"],
                        correlation_id=event.get("correlation_id"),
                    ),
                    mandatory=False,
                )
            except Exception:
                self.close()
                raise

    def close(self):
        try:
            if self._conn and self._conn.is_open:
                self._conn.close()
        except Exception:
            pass
        self._conn = None
        self._ch = None


def ping_broker() -> bool:
    try:
        conn = pika.BlockingConnection(_params())
        conn.close()
        return True
    except Exception:
        return False


def start_consumer(queue: str, routing_keys: list[str], handler: Callable[[dict], None]) -> threading.Thread:
    """Run a blocking consumer in a daemon thread; reconnects forever.

    handler(event) must be idempotent. If it raises, the message is dead-lettered.
    """

    def _run():
        while True:
            try:
                conn = pika.BlockingConnection(_params())
                ch = conn.channel()
                ch.exchange_declare(exchange=EXCHANGE, exchange_type="topic", durable=True)
                dlx = f"{EXCHANGE}.dlx"
                ch.exchange_declare(exchange=dlx, exchange_type="fanout", durable=True)
                ch.queue_declare(queue=f"{queue}.dlq", durable=True)
                ch.queue_bind(queue=f"{queue}.dlq", exchange=dlx)
                ch.queue_declare(queue=queue, durable=True, arguments={"x-dead-letter-exchange": dlx})
                for key in routing_keys:
                    ch.queue_bind(queue=queue, exchange=EXCHANGE, routing_key=key)
                ch.basic_qos(prefetch_count=10)

                def _on_message(channel, method, _props, body):
                    try:
                        handler(json.loads(body))
                        channel.basic_ack(method.delivery_tag)
                    except Exception:
                        log.exception("event handling failed; sending to DLQ")
                        channel.basic_nack(method.delivery_tag, requeue=False)

                ch.basic_consume(queue=queue, on_message_callback=_on_message)
                log.info("consumer started on queue %s (%s)", queue, ",".join(routing_keys))
                ch.start_consuming()
            except Exception as exc:
                log.warning("consumer connection lost (%s); retrying in 3s", exc)
                time.sleep(3)

    t = threading.Thread(target=_run, name=f"consumer-{queue}", daemon=True)
    t.start()
    return t
