from __future__ import annotations

import argparse
import faulthandler
import logging
import signal
import sys

from puppet.core import load_config
from puppet.expression import create_eye_displays
from puppet.forget import apply_pending_resets
from puppet.hardware.mouth_debug import configure_mouth_logging
from puppet.orchestrator import Orchestrator


def _configure_logging(config: dict) -> None:
  log_cfg = config.get("logging", {})
  level = log_cfg.get("level", "INFO")
  level_no = getattr(logging, str(level).upper(), logging.INFO)
  logging.basicConfig(
    level=level_no,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
  )
  for name, logger_level in log_cfg.get("loggers", {}).items():
    logging.getLogger(name).setLevel(
      getattr(logging, str(logger_level).upper(), logging.DEBUG)
    )


RESTART_EXIT_CODE = 75
_restart_requested = False


def _install_shutdown_signals() -> None:
  """Run normal cleanup on SIGTERM (systemd, docker stop, kill) as well as Ctrl+C."""

  def _interrupt(signum: int, frame: object) -> None:
    del signum, frame
    raise KeyboardInterrupt

  def _restart(signum: int, frame: object) -> None:
    global _restart_requested
    del signum, frame
    _restart_requested = True
    logging.getLogger(__name__).info("Restart requested (SIGUSR1)")
    raise KeyboardInterrupt

  signal.signal(signal.SIGTERM, _interrupt)
  if hasattr(signal, "SIGUSR1"):
    signal.signal(signal.SIGUSR1, _restart)


def main(argv: list[str] | None = None) -> int:
  # A crash in native code (STT, LLM, TTS, USB) otherwise leaves no trace of where it was.
  faulthandler.enable()
  parser = argparse.ArgumentParser(description="Puppet voice chatbot")
  parser.add_argument(
    "--config",
    default="config",
    help="Path to config directory (default: config/)",
  )
  parser.add_argument(
    "--language",
    "-l",
    choices=None,
    metavar="CODE",
    help="Language profile (en_1, fr_1, de_1, de_2, …). Overrides config/language.active",
  )
  parser.add_argument(
    "--once",
    type=float,
    metavar="SECONDS",
    help="Listen for N seconds then exit (for testing)",
  )
  parser.add_argument(
    "--mouth-debug",
    action="store_true",
    help="Log jaw servo timelines and moves (puppet.mouth logger)",
  )
  args = parser.parse_args(argv)
  if args.language:
    from puppet.core.config import parse_language_id

    if not parse_language_id(args.language):
      parser.error("language must look like en_1, fr_1, de_1, or de_2")

  config = load_config(args.config, language=args.language)
  if args.mouth_debug:
    config.setdefault("puppet", {}).setdefault("mouth", {})["debug"] = True
  _configure_logging(config)
  configure_mouth_logging(config)
  logging.getLogger(__name__).info(
    "Language %s (restart brain to apply a change from Eye)",
    (config.get("language") or {}).get("active"),
  )
  apply_pending_resets(config)  # "forget this child" from the Eye HMI, before memory loads
  global _restart_requested
  _restart_requested = False
  _install_shutdown_signals()

  orchestrator: Orchestrator | None = None
  eyes = create_eye_displays(config)  # first, so they show the loading and, if it fails, why
  try:
    orchestrator = Orchestrator(config, eyes=eyes)
    if args.once is not None:
      orchestrator.listen_once(duration_s=args.once)
    else:
      orchestrator.run()
  except KeyboardInterrupt:
    logging.getLogger(__name__).info("Shutting down")
  except Exception:
    logging.exception("Puppet failed")
    eyes.failed()
    eyes.close(asleep=False)
    return 1
  finally:
    if orchestrator is not None:
      orchestrator.close()
    eyes.close()
  return RESTART_EXIT_CODE if _restart_requested else 0


if __name__ == "__main__":
  sys.exit(main())
