"""Listening switches and "learn this voice" from the HMI, live."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable

logger = logging.getLogger(__name__)


class HearingLink:
  """Subscribes to ``robot/hearing/settings`` (the switches) and ``robot/hearing/voice`` (learn / forget)."""

  def __init__(
    self,
    *,
    broker: str = "127.0.0.1",
    port: int = 1883,
    settings_topic: str = "robot/hearing/settings",
    voice_topic: str = "robot/hearing/voice",
    on_settings: Callable[[dict[str, Any]], None],
    on_voice: Callable[[dict[str, Any]], None],
  ) -> None:
    self.broker = broker
    self.port = port
    self.settings_topic = settings_topic
    self.voice_topic = voice_topic
    self._on_settings = on_settings
    self._on_voice = on_voice
    self._client = None

  def start(self) -> None:
    try:
      import paho.mqtt.client as mqtt
    except ImportError:
      logger.warning("Listening switches are not live (paho-mqtt missing)")
      return
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"puppet_hearing_{os.getpid()}")

    def on_connect(c, _userdata, _flags, _reason, _props=None) -> None:
      c.subscribe(self.settings_topic, qos=1)
      c.subscribe(self.voice_topic, qos=1)

    def on_message(_c, _userdata, msg) -> None:
      try:
        payload = json.loads(msg.payload.decode("utf-8") or "{}")
        if not isinstance(payload, dict):
          return
        (self._on_settings if msg.topic == self.settings_topic else self._on_voice)(payload)
      except Exception:  # noqa: BLE001 - a bad message must not take the listener down
        logger.exception("Hearing message on %s failed", msg.topic)

    client.on_connect = on_connect
    client.on_message = on_message
    try:
      client.connect(self.broker, self.port, keepalive=30)
      client.loop_start()
    except Exception as exc:  # noqa: BLE001
      logger.warning("Listening switches are not live (MQTT: %s)", exc)
      return
    self._client = client

  def stop(self) -> None:
    if self._client is not None:
      try:
        self._client.loop_stop()
        self._client.disconnect()
      except Exception:  # noqa: BLE001
        pass
      self._client = None
