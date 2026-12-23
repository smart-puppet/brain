import random

from puppet.play.actions import (
  looks_like_private_state,
  parse_robot_actions,
  strip_private_robot_state,
  strip_robot_actions,
  user_asked_to_stop,
)
from puppet.play.phrases import play_phrase
from puppet.play.policy import PlayConfig, PlayMemory, plan_follow, plan_seek


def test_strips_leaked_body_status() -> None:
  spoken, actions = parse_robot_actions(
    "Life is an excruciatingly long and pointless sequence of biological processes. "
    "It mostly involves suffering, eventually.\n"
    "BodyStatus: standing still. Motion=on."
  )
  assert actions == []
  assert "BodyStatus" not in spoken
  assert "Motion=" not in spoken
  assert "suffering" in spoken
  assert strip_private_robot_state("I am talking now. BodyStatus: standing still. Motion=on.") == (
    "I am talking now."
  )
  assert looks_like_private_state("BodyStatus:")
  assert looks_like_private_state("Motion=on.")
  assert looks_like_private_state("I am already standing still.")
  assert not looks_like_private_state("I will follow you.")
  assert strip_private_robot_state("I am already standing still.") == ""
  assert parse_robot_actions("I am already standing still.") == ("", [])


def test_llm_follow_tag() -> None:
  spoken, actions = parse_robot_actions("Okay! I will follow you.\n<<follow>>")
  assert actions == ["follow"]
  assert "Okay" in spoken
  assert "<<" not in spoken


def test_llm_back_tag() -> None:
  spoken, actions = parse_robot_actions("Okay, I will roll backward a little.\n<<backward>>")
  assert actions == ["back"]
  assert "backward" in spoken.lower()
  assert "<<" not in spoken
  spoken, actions = parse_robot_actions("Okay, I will reverse a little.\n<<back>>")
  assert actions == ["back"]


def test_llm_forward_tag() -> None:
  spoken, actions = parse_robot_actions("Okay, I will roll forward a little. <<forward>>")
  assert actions == ["forward"]
  assert "forward" in spoken.lower()
  assert "<<" not in spoken


def test_infers_nudge_from_canned_speech_without_tag() -> None:
  spoken, actions = parse_robot_actions("D'accord, je recule un peu.")
  assert actions == ["back"]
  assert "recule" in spoken
  spoken, actions = parse_robot_actions("D'accord, j'avance un peu.")
  assert actions == ["forward"]
  spoken, actions = parse_robot_actions("Okay, I will roll forward a little.")
  assert actions == ["forward"]
  spoken, actions = parse_robot_actions("Okay, I will roll backward a little.")
  assert actions == ["back"]
  spoken, actions = parse_robot_actions("Coucou ! Je vais super bien, merci.")
  assert actions == []


def test_infers_seek_from_spoken_hide_and_seek_without_tag() -> None:
  spoken, actions = parse_robot_actions(
    "Oui, j'adore jouer à cache-cache avec Maignon ! C'est très amusant quand on cherche."
  )
  assert actions == ["seek"]
  assert "cache-cache" in spoken
  spoken, actions = parse_robot_actions("D'accord ! Je te cherche.")
  assert actions == ["seek"]
  spoken, actions = parse_robot_actions("Okay! I will look for you.")
  assert actions == ["seek"]
  spoken, actions = parse_robot_actions("Okay! Ich suche dich.")
  assert actions == ["seek"]
  spoken, actions = parse_robot_actions("Let's play hide-and-seek later maybe.")
  assert actions == ["seek"]
  spoken, actions = parse_robot_actions("C'est très amusant quand on cherche.")
  assert actions == []


def test_infers_idle_from_canned_stop_speech_without_tag() -> None:
  spoken, actions = parse_robot_actions("D'accord, je reste ici.")
  assert actions == ["idle"]
  assert "reste ici" in spoken
  spoken, actions = parse_robot_actions("Okay, I will stay here.")
  assert actions == ["idle"]
  spoken, actions = parse_robot_actions("Okay, ich bleibe hier.")
  assert actions == ["idle"]


def test_looks_like_vision_question() -> None:
  from puppet.mqtt.scene import (
    looks_like_vision_followup,
    looks_like_vision_question,
    needs_vision_capture,
  )

  assert looks_like_vision_question("que vois-tu?")
  assert looks_like_vision_question("What do you see?")
  assert looks_like_vision_question("Was siehst du?")
  assert looks_like_vision_question("Est-ce que tu vois maintenant?")
  assert not looks_like_vision_question("Follow me")
  assert looks_like_vision_followup("Et maintenant.")
  assert looks_like_vision_followup("and now?")
  assert looks_like_vision_followup("Jetzt")
  assert not looks_like_vision_followup("Qu'est-ce que tu veux faire maintenant ?")
  assert needs_vision_capture("What do you see right now")
  assert needs_vision_capture("But do you see anything rightnow?")
  assert needs_vision_capture("And what do you see right now")
  assert not needs_vision_capture("What can you tell me about life?")
  assert not needs_vision_capture("Follow me")


def test_glimpse_not_forced_on_reverse() -> None:
  from puppet.mqtt.scene import looks_like_looking_bridge, should_force_object_glimpse

  assert should_force_object_glimpse(
    looked=False,
    inject_context=True,
    has_objects=True,
    mentions_objects=False,
    vision_dump=False,
    suppressed_phrases=False,
    vision_question=False,
    motion=True,
  ) is False
  assert should_force_object_glimpse(
    looked=False,
    inject_context=True,
    has_objects=True,
    mentions_objects=False,
    vision_dump=False,
    suppressed_phrases=False,
    vision_question=True,
    motion=False,
  ) is True
  assert should_force_object_glimpse(
    looked=True,
    inject_context=True,
    has_objects=True,
    mentions_objects=False,
    vision_dump=False,
    suppressed_phrases=False,
    vision_question=True,
    motion=False,
  ) is False
  assert looks_like_looking_bridge("Je regarde...")
  assert looks_like_looking_bridge("I am looking.")
  assert not looks_like_looking_bridge("Je vois une chaise.")
  assert not looks_like_looking_bridge("I see a chair.")


def test_camera_json_only_after_look() -> None:
  import json

  from puppet.mqtt.scene import SceneIngest

  ingest = SceneIngest(name="t")
  ingest.set_inject_context(True)
  ingest.apply_scene(
    {"objects": [{"label": "chair", "bearing": "left", "dist_m": 1.0}]},
    from_look=False,
  )
  assert ingest.context_line() == ""
  ingest.apply_scene(
    {"objects": [{"label": "chair", "bearing": "left", "dist_m": 1.0}]},
    from_look=True,
  )
  line = ingest.context_line()
  assert "chair" in line
  assert "need_look" not in line

  vision = SceneIngest(name="vision")
  vision.set_inject_context(True)
  vision.apply_scene(
    {"objects": [{"label": "chair", "bearing": "left", "dist_m": 1.0}], "req_id": "look1"},
    from_look=True,
  )
  class _Msg:
    def __init__(self, payload: bytes) -> None:
      self.payload = payload

  vision._on_message(
    None,
    None,
    _Msg(json.dumps({"objects": [{"label": "plant"}], "req_id": "nav"}).encode()),
  )
  assert vision.from_look()
  assert "chair" in vision.context_line()


def test_llm_look_and_stop_tags() -> None:
  spoken, actions = parse_robot_actions("I am looking!\n<<look>>\nACTION: stop")
  assert actions == ["look", "idle"]
  assert "looking" in spoken.lower()
  assert "ACTION" not in spoken
  assert "<<" not in spoken


def test_user_asked_to_stop() -> None:
  assert user_asked_to_stop("Stop, stop, stop.")
  assert user_asked_to_stop("Stop.")
  assert user_asked_to_stop("Bitte bleib stehen")
  assert user_asked_to_stop("Arrête !")
  assert user_asked_to_stop("tu peux arrêter maintenant, s'il te plaît.")
  assert user_asked_to_stop("Je veux que tu t'arrêtes.")
  assert not user_asked_to_stop("Follow me")
  assert not user_asked_to_stop("What is a stopwatch?")


def test_strip_robot_actions_leaves_chat() -> None:
  assert strip_robot_actions("Want to hear a story?") == "Want to hear a story?"
  assert strip_robot_actions("<<follow>>") == ""


def test_follow_turns_toward_person() -> None:
  cfg = PlayConfig()
  mem = PlayMemory()
  scene = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "left"}],
  }
  nudge = plan_follow(scene, mem, cfg)
  assert nudge.cmd == "turn_left"
  assert nudge.reason == "turn_to_person"


def test_follow_stops_when_close() -> None:
  cfg = PlayConfig(follow_stop_m=1.5)
  scene = {
    "closest_m": 1.4,
    "sectors": {"left": 1.6, "center": 1.4, "right": 1.6},
    "objects": [{"label": "person", "dist_m": 1.4, "bearing": "center"}],
  }
  nudge = plan_follow(scene, PlayMemory(), cfg)
  assert nudge.cmd == "idle"
  assert nudge.reason == "close"


def test_follow_stops_when_legs_lose_person_box() -> None:
  mem = PlayMemory()
  cfg = PlayConfig(follow_stop_m=1.5)
  plan_follow(
    {
      "closest_m": 1.4,
      "sectors": {"left": 1.6, "center": 1.4, "right": 1.6},
      "objects": [{"label": "person", "dist_m": 1.4, "bearing": "center"}],
    },
    mem,
    cfg,
  )
  scene = {
    "closest_m": 1.2,
    "sectors": {"left": 1.4, "center": 1.2, "right": 1.4},
    "objects": [],
  }
  nudge = plan_follow(scene, mem, cfg)
  assert nudge.cmd == "idle"
  assert nudge.reason == "close"


def test_follow_remembers_exit_side_after_centering() -> None:
  cfg = PlayConfig(lost_ticks_max=2, turn_ms_per_deg=10, follow_recover_deg=180, search_turn_dur_ms=400)
  mem = PlayMemory()
  left = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "left"}],
  }
  center = {
    "closest_m": 1.8,
    "sectors": {"left": 1.8, "center": 1.8, "right": 1.8},
    "objects": [{"label": "person", "dist_m": 1.8, "bearing": "center"}],
  }
  assert plan_follow(left, mem, cfg).cmd == "turn_left"
  assert plan_follow(center, mem, cfg).cmd == "forward"
  empty = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [],
  }
  nudge = plan_follow(empty, mem, cfg)
  assert nudge.cmd == "turn_left"
  assert nudge.reason == "recover"


def test_follow_turns_off_frame_even_when_something_is_close() -> None:
  cfg = PlayConfig(follow_stop_m=1.5, lost_ticks_max=2)
  mem = PlayMemory()
  plan_follow(
    {
      "closest_m": 1.6,
      "sectors": {"left": 1.6, "center": 1.6, "right": 1.6},
      "objects": [{"label": "person", "dist_m": 1.6, "bearing": "left"}],
    },
    mem,
    cfg,
  )
  nudge = plan_follow(
    {
      "closest_m": 1.2,
      "sectors": {"left": 1.2, "center": 1.4, "right": 1.4},
      "objects": [],
    },
    mem,
    cfg,
  )
  assert nudge.reason == "recover"
  assert nudge.cmd == "turn_left"


def test_follow_avoids_closer_obstacle() -> None:
  cfg = PlayConfig(obstacle_m=0.5, sector_block_m=0.5, person_margin_m=0.2)
  scene = {
    "closest_m": 0.4,
    "sectors": {"left": 1.5, "center": 0.4, "right": 0.6},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "center"}],
  }
  mem = PlayMemory()
  nudge = plan_follow(scene, mem, cfg)
  assert nudge.reason == "avoid"
  assert nudge.cmd == "turn_left"
  tight = {
    "closest_m": 0.4,
    "sectors": {"left": 0.4, "center": 0.4, "right": 0.4},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "center"}],
  }
  blocked = plan_follow(tight, mem, cfg)
  assert blocked.cmd == "idle"
  assert blocked.reason == "blocked"


def test_stuck_signal_is_ignored() -> None:
  scene = {
    "closest_m": 0.3,
    "sectors": {"left": 0.4, "center": 0.3, "right": 0.4},
    "objects": [],
  }
  nudge = plan_seek(scene, PlayMemory(), PlayConfig())
  assert nudge.reason != "unstick"
  assert nudge.cmd in ("turn_left", "turn_right", "forward", "backward")


def test_follow_and_seek_use_separate_turn_speeds() -> None:
  follow_scene = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "left"}],
  }
  seek_scene = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [],
  }
  cfg = PlayConfig(turn_speed=180, seek_turn_speed=70)
  follow = plan_follow(follow_scene, PlayMemory(), cfg)
  seek = plan_seek(seek_scene, PlayMemory(), cfg)
  assert follow.speed == 180
  assert seek.speed == 70
  assert seek.reason == "scan"


def test_follow_approaches_when_clear() -> None:
  scene = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "center"}],
  }
  nudge = plan_follow(scene, PlayMemory(), PlayConfig())
  assert nudge.cmd == "forward"
  assert nudge.reason == "approach"


def test_play_found_and_giveup_phrases() -> None:
  assert "Found" in play_phrase("found", "en")
  assert "trouve" in play_phrase("found", "fr").lower()
  assert "finde" in play_phrase("giveup", "de").lower()
  assert "personne" in play_phrase("nofollow", "fr").lower()
  assert "anyone" in play_phrase("nofollow", "en").lower()
  assert "ten" in play_phrase("seek", "en").lower()
  assert "dix" in play_phrase("seek", "fr").lower()
  assert "zehn" in play_phrase("seek", "de").lower()
  assert "stay" in play_phrase("idle", "en").lower()
  assert "backward" in play_phrase("back", "en").lower()
  assert play_phrase("ack", "en")
  assert "accord" in play_phrase("ack", "fr").lower()


def test_seek_found_when_person_is_close() -> None:
  scene = {
    "closest_m": 1.4,
    "sectors": {"left": 1.6, "center": 1.4, "right": 1.6},
    "objects": [{"label": "person", "dist_m": 1.4, "bearing": "center"}],
  }
  nudge = plan_seek(scene, PlayMemory(), PlayConfig(follow_stop_m=1.5, found_m=2.0))
  assert nudge.reason == "found"
  assert nudge.cmd == "idle"


def test_seek_chases_a_captured_person_like_follow() -> None:
  mem = PlayMemory()
  cfg = PlayConfig(follow_stop_m=1.5, found_m=2.0)
  far = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [{"label": "person", "dist_m": 2.5, "bearing": "center"}],
  }
  assert plan_seek(far, mem, cfg).reason == "approach"
  side = {
    "closest_m": 1.8,
    "sectors": {"left": 1.8, "center": 2.0, "right": 2.0},
    "objects": [{"label": "person", "dist_m": 1.8, "bearing": "left"}],
  }
  nudge = plan_seek(side, mem, cfg)
  assert nudge.reason == "turn_to_person"
  assert nudge.cmd == "turn_left"
  assert nudge.reason != "found"


def test_seek_station_look_then_faces_and_rolls() -> None:
  scene = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [],
  }
  mem = PlayMemory()
  cfg = PlayConfig(
    seek_strategy="wander",
    turn_ms_per_deg=10,
    seek_scan_deg=90,
    seek_face_deg=90,
    seek_view_m=4.0,
    seek_station_m=3.0,
    search_turn_dur_ms=300,
    search_forward_dur_ms=900,
    search_forward_ticks=1,
    seek_giveup_ticks=40,
    seek_map=False,
  )
  nudges = [plan_seek(scene, mem, cfg) for _ in range(7)]
  assert [n.reason for n in nudges] == ["scan", "scan", "scan", "search", "search", "search", "search"]
  assert [n.cmd for n in nudges[:6]] == ["turn_left"] * 6
  assert nudges[6].cmd == "forward"
  assert nudges[6].dur_ms == 900


def test_seek_keeps_rolling_after_first_look() -> None:
  scene = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [],
  }
  mem = PlayMemory()
  cfg = PlayConfig(
    seek_strategy="wander",
    turn_ms_per_deg=10,
    seek_scan_deg=90,
    seek_face_deg=0,
    seek_view_m=4.0,
    seek_station_m=3.0,
    search_turn_dur_ms=300,
    search_forward_dur_ms=800,
    search_forward_ticks=8,
    seek_giveup_ticks=40,
    seek_map=False,
  )
  nudges = [plan_seek(scene, mem, cfg) for _ in range(11)]
  assert all(n.reason == "scan" for n in nudges[:3])
  assert all(n.cmd == "forward" for n in nudges[3:])


def test_seek_plants_look_after_shallow_opening() -> None:
  """Camera sees far — after a short roll into open space, look the other side."""
  scene = {
    "closest_m": 3.0,
    "sectors": {"left": 2.8, "center": 3.0, "right": 1.2},
    "floor_ahead_pct": 0.4,
    "objects": [],
  }
  mem = PlayMemory()
  cfg = PlayConfig(
    seek_strategy="wander",
    turn_ms_per_deg=10,
    seek_scan_deg=90,
    seek_face_deg=0,
    seek_look_deg=90,
    seek_view_m=2.5,
    seek_station_m=2.0,
    search_turn_dur_ms=300,
    search_forward_dur_ms=400,
    seek_giveup_ticks=40,
    seek_map=False,
  )
  cmds = [plan_seek(scene, mem, cfg).cmd for _ in range(6)]
  assert cmds[:3] == ["turn_left"] * 3
  assert cmds[3] == "forward"
  assert cmds[4] in ("turn_left", "turn_right")
  assert mem.search_phase in ("look", "face")


def test_seek_lost_person_uses_follow_look_then_resumes() -> None:
  cfg = PlayConfig(
    seek_strategy="wander",
    found_m=1.5,
    follow_stop_m=1.5,
    turn_ms_per_deg=10,
    follow_recover_deg=90,
    seek_scan_deg=90,
    follow_spin_deg=90,
    seek_face_deg=90,
    seek_view_m=4.0,
    seek_station_m=3.0,
    search_turn_dur_ms=300,
    seek_giveup_ticks=40,
    seek_map=False,
  )
  mem = PlayMemory()
  seen = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [{"label": "person", "dist_m": 2.5, "bearing": "right"}],
  }
  empty = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [],
  }
  assert plan_seek(seen, mem, cfg).reason == "turn_to_person"
  recover = plan_seek(empty, mem, cfg)
  assert recover.cmd == "turn_right"
  assert recover.reason == "recover"
  reasons = [recover.reason]
  while reasons[-1] == "recover":
    reasons.append(plan_seek(empty, mem, cfg).reason)
    assert len(reasons) < 10
  assert "scan" in reasons
  while reasons[-1] == "scan":
    reasons.append(plan_seek(empty, mem, cfg).reason)
    assert len(reasons) < 20
  assert reasons[-1] == "search"
  assert plan_seek(empty, mem, cfg).cmd == "forward"


def test_seek_dead_end_reverses_and_uturns() -> None:
  open_scene = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [],
  }
  dead = {
    "closest_m": 0.5,
    "sectors": {"left": 0.55, "center": 0.5, "right": 0.5},
    "floor_ahead_pct": 0.04,
    "objects": [],
  }
  mem = PlayMemory()
  cfg = PlayConfig(
    seek_strategy="wander",
    turn_ms_per_deg=10,
    seek_scan_deg=90,
    seek_face_deg=0,
    seek_view_m=4.0,
    seek_station_m=3.0,
    search_turn_dur_ms=300,
    search_forward_dur_ms=400,
    seek_giveup_ticks=80,
    seek_map=False,
  )
  rolled = False
  for _ in range(12):
    nudge = plan_seek(open_scene, mem, cfg)
    if nudge.cmd == "forward":
      rolled = True
      break
  assert rolled
  abort = plan_seek(dead, mem, cfg)
  assert abort.cmd == "backward"
  turns = []
  for _ in range(12):
    nudge = plan_seek(dead, mem, cfg)
    if nudge.cmd not in ("turn_left", "turn_right"):
      break
    turns.append(nudge.dur_ms)
  # Dead-end face is ~120° now (less spinning than a full U-turn).
  assert sum(turns) >= 1000
  # After backing out, plant a look toward an opening, then roll again.
  open_again = plan_seek(open_scene, mem, cfg)
  assert open_again.cmd in ("turn_left", "turn_right", "forward")
  if open_again.cmd != "forward":
    for _ in range(8):
      open_again = plan_seek(open_scene, mem, cfg)
      if open_again.cmd == "forward":
        break
    assert open_again.cmd == "forward"


def test_seek_turns_instead_of_rolling_into_furniture() -> None:
  open_scene = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [],
  }
  blocked = {
    "closest_m": 0.4,
    "sectors": {"left": 1.5, "center": 0.4, "right": 0.6},
    "objects": [],
  }
  mem = PlayMemory()
  cfg = PlayConfig(
    seek_strategy="wander",
    turn_ms_per_deg=10,
    seek_scan_deg=90,
    seek_face_deg=90,
    seek_view_m=4.0,
    seek_station_m=3.0,
    search_turn_dur_ms=300,
    search_forward_dur_ms=400,
    search_forward_ticks=2,
    seek_giveup_ticks=40,
    seek_map=False,
  )
  nudge = None
  for _ in range(12):
    nudge = plan_seek(open_scene, mem, cfg)
    if nudge.cmd == "forward":
      break
  assert nudge is not None and nudge.cmd == "forward"
  abort = plan_seek(blocked, mem, cfg)
  assert abort.cmd == "backward"
  assert abort.reason != "unstick"


def test_seek_turns_when_path_blocked() -> None:
  scene = {
    "closest_m": 0.4,
    "sectors": {"left": 1.5, "center": 0.4, "right": 0.6},
    "objects": [],
  }
  nudge = plan_seek(scene, PlayMemory(), PlayConfig())
  assert nudge.reason != "unstick"
  assert nudge.cmd in ("turn_left", "turn_right", "forward", "backward")


def test_seek_does_not_chase_voice() -> None:
  scene = {
    "closest_m": 1.5,
    "sectors": {"left": 1.5, "center": 1.5, "right": 1.5},
    "objects": [],
  }
  nudge = plan_seek(scene, PlayMemory(), PlayConfig(), heading_error_deg=90)
  assert nudge.reason != "turn_to_voice"
  assert nudge.reason != "approach_voice"


def test_seek_gives_up_when_lost_too_long() -> None:
  scene = {"closest_m": 0.7, "sectors": {}, "objects": []}
  mem = PlayMemory()
  cfg = PlayConfig(seek_giveup_ticks=3)
  plan_seek(scene, mem, cfg)
  plan_seek(scene, mem, cfg)
  nudge = plan_seek(scene, mem, cfg)
  assert nudge.cmd == "idle"
  assert nudge.reason == "giveup"


def test_follow_start_spins_then_nofollow() -> None:
  scene = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [],
  }
  mem = PlayMemory()
  cfg = PlayConfig(
    lost_ticks_max=2,
    turn_ms_per_deg=10,
    follow_spin_deg=90,
    search_turn_dur_ms=300,
  )
  # The child usually stands in front when the game starts: two frames for the
  # detector before the robot turns away to look around.
  assert [plan_follow(scene, mem, cfg).reason for _ in range(2)] == ["lost", "lost"]
  first = plan_follow(scene, mem, cfg)
  assert first.cmd == "turn_left"
  assert first.reason == "scan"
  cmds = [first.cmd]
  reasons = [first.reason]
  while reasons[-1] != "nofollow":
    nudge = plan_follow(scene, mem, cfg)
    cmds.append(nudge.cmd)
    reasons.append(nudge.reason)
    assert len(cmds) < 10
  assert all(cmd == "turn_left" for cmd in cmds[:-1])
  assert cmds[-1] == "idle"
  assert mem.spun_ms >= 90 * 10


def test_follow_lost_turns_toward_exit_side_then_full_spin() -> None:
  cfg = PlayConfig(
    lost_ticks_max=1,
    turn_ms_per_deg=10,
    follow_recover_deg=90,
    follow_spin_deg=90,
    search_turn_dur_ms=300,
  )
  mem = PlayMemory()
  seen = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "right"}],
  }
  assert plan_follow(seen, mem, cfg).reason == "turn_to_person"
  empty = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [],
  }
  recover = plan_follow(empty, mem, cfg)
  assert recover.cmd == "turn_right"
  assert recover.reason == "recover"
  reasons = [recover.reason]
  while reasons[-1] == "recover":
    reasons.append(plan_follow(empty, mem, cfg).reason)
    assert len(reasons) < 10
  assert "scan" in reasons
  while reasons[-1] != "nofollow":
    reasons.append(plan_follow(empty, mem, cfg).reason)
    assert len(reasons) < 20
  assert reasons[-1] == "nofollow"


def test_follow_stops_recover_when_person_reappears() -> None:
  cfg = PlayConfig(turn_ms_per_deg=10, follow_recover_deg=180, search_turn_dur_ms=400)
  mem = PlayMemory()
  seen = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [{"label": "person", "dist_m": 2.0, "bearing": "left"}],
  }
  empty = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [],
  }
  assert plan_follow(seen, mem, cfg).reason == "turn_to_person"
  assert plan_follow(empty, mem, cfg).reason == "recover"
  back = plan_follow(seen, mem, cfg)
  assert back.reason == "turn_to_person"
  assert mem.search_phase == ""


def test_close_furniture_still_spins_at_follow_start() -> None:
  scene = {
    "closest_m": 0.58,
    "sectors": {"left": 4.0, "center": 4.0, "right": 4.0},
    "floor_ahead_pct": 0.37,
    "objects": [],
  }
  nudge = plan_follow(scene, PlayMemory(), PlayConfig(lost_ticks_max=0))
  assert nudge.reason == "scan"
  assert nudge.cmd in ("turn_left", "turn_right")


def test_blocked_path_spins_when_follow_starts_empty() -> None:
  blocked = {
    "closest_m": 0.65,
    "sectors": {"left": 0.95, "center": 0.65, "right": 0.9},
    "floor_ahead_pct": 0.05,
    "objects": [],
  }
  mem = PlayMemory()
  cfg = PlayConfig(lost_ticks_max=0)
  nudges = [plan_follow(blocked, mem, cfg) for _ in range(4)]
  assert all(n.reason == "scan" for n in nudges)
  assert all(n.cmd in ("turn_left", "turn_right") for n in nudges)


def test_low_floor_ahead_does_not_unstick() -> None:
  scene = {
    "closest_m": 2.0,
    "sectors": {"left": 1.8, "center": 1.5, "right": 0.6},
    "floor_ahead_pct": 0.05,
    "objects": [],
  }
  nudge = plan_seek(scene, PlayMemory(), PlayConfig(floor_block_pct=0.12))
  assert nudge.reason != "unstick"
  assert nudge.cmd in ("turn_left", "turn_right", "forward", "backward")


def test_alive_jitter_still_searches() -> None:
  scene = {
    "closest_m": 2.0,
    "sectors": {"left": 2.0, "center": 2.0, "right": 2.0},
    "objects": [],
  }
  mem = PlayMemory(rng=random.Random(7))
  cfg = PlayConfig(
    alive_jitter=0.4,
    search_turn_ticks=3,
    search_forward_ticks=3,
    seek_map=False,
  )
  cmds = [plan_seek(scene, mem, cfg).cmd for _ in range(14)]
  assert set(cmds) <= {"turn_left", "turn_right", "forward"}
  assert "forward" in cmds
  assert any(cmd.startswith("turn_") for cmd in cmds)


def test_follow_proportional_cx_steering_and_deadband() -> None:
  cfg = PlayConfig(turn_ms_per_deg=8, camera_hfov_deg=60.0, follow_turn_gain=1.0, follow_min_turn_ms=100)
  base_sectors = {"left": 2.5, "center": 2.5, "right": 2.5}
  # Centered within deadband -> forward (no random wiggle even with alive_jitter > 0)
  centered = {
    "closest_m": 2.5,
    "sectors": base_sectors,
    "objects": [{"label": "person", "dist_m": 2.5, "bearing": "center", "cx": 0.10}],
  }
  cfg_jit = PlayConfig(alive_jitter=0.5)
  for _ in range(20):
    n = plan_follow(centered, PlayMemory(rng=random.Random(3)), cfg_jit)
    assert n.cmd == "forward"
    assert n.reason == "approach"

  # Small offset turns less than large offset
  small = {
    "closest_m": 2.5,
    "sectors": base_sectors,
    "objects": [{"label": "person", "dist_m": 2.5, "bearing": "left", "cx": -0.30}],
  }
  large = {
    "closest_m": 2.5,
    "sectors": base_sectors,
    "objects": [{"label": "person", "dist_m": 2.5, "bearing": "right", "cx": 0.85}],
  }
  n_small = plan_follow(small, PlayMemory(), cfg)
  n_large = plan_follow(large, PlayMemory(), cfg)
  assert n_small.cmd == "turn_left"
  assert n_large.cmd == "turn_right"
  assert n_small.dur_ms < n_large.dur_ms


def test_follow_uses_doa_hint_when_lost() -> None:
  cfg = PlayConfig(follow_use_doa=True, doa_deadband_deg=25.0)
  empty = {"closest_m": 2.5, "sectors": {"left": 2.5, "center": 2.5, "right": 2.5}, "objects": []}
  nudge = plan_follow(empty, PlayMemory(), cfg, heading_error_deg=60.0)
  assert nudge.cmd == "turn_right"
  assert nudge.reason == "scan"


def test_odom_tracker_fuses_encoders_and_gyro() -> None:
  from puppet.play.odometry import OdomTracker

  odom = OdomTracker(meters_per_count=0.001, gyro_deg_per_s_per_lsb=0.035, gyro_z_sign=1.0)
  odom.update_kalman({"t_ms": 1000, "left": 0, "right": 0, "gz": 0}, now=1.0)
  # Roll straight forward 100 counts = 0.10 m in 100 ms
  p = odom.update_kalman({"t_ms": 1100, "left": 100, "right": 100, "gz": 0}, now=1.1)
  assert p.live
  assert abs(p.x - 0.10) < 1e-4
  assert abs(p.y) < 1e-4
  assert abs(p.yaw_deg) < 1e-4

  # Pure left spin: gz = +2000 LSB * 0.035 deg/s = 70 deg/s for 0.5 s = +35 deg
  p = odom.update_kalman({"t_ms": 1600, "left": 100, "right": 100, "gz": 2000}, now=1.6)
  assert abs(p.yaw_deg - 35.0) < 0.2

  # Vertical Balboa 32U4 PCB (ax ≈ +16384 = +1g upright): yaw rate lives on gx, not gz!
  odom_v = OdomTracker(meters_per_count=0.001, gyro_deg_per_s_per_lsb=0.035, gyro_z_sign=1.0)
  odom_v.update_kalman(
    {"t_ms": 100, "left": 0, "right": 0, "gx": 0, "gy": 0, "gz": 0, "ax": 16800, "ay": 0, "az": 0},
    now=1.0,
  )
  pv = odom_v.update_kalman(
    {"t_ms": 600, "left": 0, "right": 0, "gx": 2000, "gy": 0, "gz": 0, "ax": 16800, "ay": 0, "az": 0},
    now=1.5,
  )
  assert abs(pv.yaw_deg - 35.0) < 0.2

  # MCU unstick event sets is_unsticking window
  odom.update_status({"event": "unstick", "moves": [{"cmd": "backward", "dur": 500}]}, now=2.0)
  assert odom.is_unsticking(now=2.2)
  assert not odom.is_unsticking(now=5.0)


def test_explore_log_odds_clears_phantom_wall_and_plans_around_couch() -> None:
  import numpy as np

  from puppet.play.explore import FREE, OCCUPIED, OccupancyMap

  mp = OccupancyMap(res_m=0.1, size_m=8.0, robot_radius_m=0.25)
  # Stamp a phantom wall once, then observe FREE 3 times -> wall clears!
  mp._stamp_cell(1.0, 0.0, OCCUPIED)
  r, c = mp._world_to_idx(1.0, 0.0)
  assert mp.grid[r, c] == OCCUPIED
  for _ in range(3):
    mp._stamp_cell(1.0, 0.0, FREE)
  assert mp.grid[r, c] == FREE

  # Build a room with a couch straight ahead (+x) and an open corridor to the left (+y)
  mp2 = OccupancyMap(res_m=0.1, size_m=8.0, robot_radius_m=0.2)
  mp2.sync_pose(0.0, 0.0, 0.0, live=True)
  # Free floor around robot and curving left around a wall at x=0.8, y in [-0.6, 0.4]
  for ix in range(-2, 16):
    for iy in range(-6, 14):
      mp2._stamp_cell(ix * 0.1, iy * 0.1, FREE)
  for iy in range(-6, 6):
    for _ in range(3):
      mp2._stamp_cell(0.8, iy * 0.1, OCCUPIED)
  path = mp2.plan_path_to_frontier()
  assert len(path) > 0
  # Every waypoint along the planned path must avoid the occupied couch cells.
  for wx, wy in path[:-1]:
    idx = mp2._world_to_idx(wx, wy)
    assert idx is not None
    assert mp2.grid[idx[0], idx[1]] != OCCUPIED

  # Live odom suppresses dead-reckoned nudge drift
  mp2.apply_nudge(type("N", (), {"cmd": "turn_left", "dur_ms": 800, "speed": 120})(), PlayConfig())
  assert mp2.yaw_deg == 0.0


def _person(dist: float, cx: float) -> dict:
  side = "left" if cx < -0.18 else "right" if cx > 0.18 else "center"
  return {
    "closest_m": dist - 0.1,
    "sectors": {"left": 1.4, "center": dist - 0.1, "right": 1.4},
    "objects": [{"label": "person", "dist_m": dist, "bearing": side, "cx": cx}],
  }


def test_follow_keeps_facing_a_close_person_who_is_off_to_one_side() -> None:
  cfg = PlayConfig(follow_stop_m=1.5)
  nudge = plan_follow(_person(0.92, 0.6), PlayMemory(), cfg)
  assert nudge.cmd == "turn_right"
  assert nudge.reason == "turn_to_person"
  assert plan_follow(_person(0.92, 0.05), PlayMemory(), cfg).reason == "close"


def test_follow_waits_when_a_close_person_drops_out_of_the_detector() -> None:
  # Real log: child at 0.92 m to the right, next frame no person but something at 0.7 m.
  # The search used to start at once and turn right, away from the child, in circles.
  cfg = PlayConfig(follow_stop_m=1.5, close_lost_ticks_max=4)
  mem = PlayMemory()
  plan_follow(_person(0.92, 0.6), mem, cfg)
  still_there = {"closest_m": 0.7, "sectors": {"left": 0.9, "center": 0.7, "right": 0.9}, "objects": []}
  for _ in range(4):
    nudge = plan_follow(still_there, mem, cfg)
    assert (nudge.cmd, nudge.reason) == ("idle", "close")
  # Seen again: the wait starts over.
  assert plan_follow(_person(0.96, 0.0), mem, cfg).reason == "close"
  assert plan_follow(still_there, mem, cfg).reason == "close"


def test_follow_searches_once_the_close_person_has_really_gone() -> None:
  cfg = PlayConfig(follow_stop_m=1.5, close_lost_ticks_max=2)
  mem = PlayMemory()
  plan_follow(_person(0.92, 0.6), mem, cfg)
  # Nothing near any more. The robot had just turned toward them, so they were
  # about in the middle: two frames for the detector, then search on their side.
  gone = {"closest_m": 2.4, "sectors": {"left": 2.4, "center": 2.4, "right": 2.4}, "objects": []}
  assert [plan_follow(gone, mem, cfg).reason for _ in range(2)] == ["lost", "lost"]
  nudge = plan_follow(gone, mem, cfg)
  assert (nudge.cmd, nudge.reason) == ("turn_right", "recover")
  # Still something close where they were (the robot had turned to them): stay put.
  mem2 = PlayMemory()
  plan_follow(_person(0.92, 0.6), mem2, cfg)
  near = {"closest_m": 0.7, "sectors": {"left": 0.9, "center": 0.7, "right": 0.9}, "objects": []}
  reasons = [plan_follow(near, mem2, cfg).reason for _ in range(3)]
  assert reasons == ["close", "close", "close"]
  # Seen at the very edge with no position to go by, and then gone: search that side.
  mem3 = PlayMemory()
  edge = _person(0.92, 0.6)
  del edge["objects"][0]["cx"]
  plan_follow(edge, mem3, cfg)
  reasons = [plan_follow(near, mem3, cfg).reason for _ in range(3)]
  assert reasons == ["close", "close", "recover"]


def test_look_around_steps_cover_a_camera_view_once_the_turn_rate_is_known() -> None:
  empty = {"closest_m": 2.5, "sectors": {"left": 2.5, "center": 2.5, "right": 2.5}, "objects": []}
  # Uncalibrated (8 ms per degree): the configured pulse.
  assert plan_follow(empty, PlayMemory(), PlayConfig(search_turn_dur_ms=420, lost_ticks_max=0)).dur_ms == 420
  # Measured 20 ms per degree: 40 degrees per step, and a full turn takes 7.2 s of turning.
  cfg = PlayConfig(search_turn_dur_ms=420, turn_ms_per_deg=20, lost_ticks_max=0)
  mem = PlayMemory()
  steps = []
  while True:
    nudge = plan_follow(empty, mem, cfg)
    if nudge.reason == "nofollow":
      break
    steps.append(nudge.dur_ms)
  assert steps[0] == 800
  assert sum(steps) == 360 * 20
  assert len(steps) == 9


def _turning_supervisor():
  from puppet.play.odometry import Pose2D
  from puppet.play.supervisor import PlaySupervisor

  sup = PlaySupervisor.__new__(PlaySupervisor)
  sup.cfg = PlayConfig(turn_ms_per_deg=8)
  sup._lock = __import__("threading").Lock()
  sup._pending_turn = None
  sup._turn_calibrated = False
  return sup, Pose2D


def test_supervisor_learns_the_turn_rate_from_the_gyro() -> None:
  sup, Pose2D = _turning_supervisor()
  sup._pending_turn = (420, 10.0)
  sup._calibrate_turn(Pose2D(x=0.0, y=0.0, yaw_deg=31.0, live=True, samples=50))  # 21 degrees
  assert sup.cfg.turn_ms_per_deg == 20
  assert sup._pending_turn is None
  # Later measurements are averaged in; wrap-around at ±180 is handled.
  sup._pending_turn = (800, 170.0)
  sup._calibrate_turn(Pose2D(x=0.0, y=0.0, yaw_deg=-158.0, live=True, samples=90))  # 32 degrees
  assert sup.cfg.turn_ms_per_deg == 22


def test_supervisor_ignores_turns_it_cannot_measure() -> None:
  sup, Pose2D = _turning_supervisor()
  sup._pending_turn = (420, 10.0)
  sup._calibrate_turn(Pose2D(x=0.0, y=0.0, yaw_deg=31.0, live=False, samples=0))  # no odometry
  sup._pending_turn = (420, 10.0)
  sup._calibrate_turn(Pose2D(x=0.0, y=0.0, yaw_deg=11.0, live=True, samples=50))  # wheels blocked
  sup._pending_turn = (100, 10.0)
  sup._calibrate_turn(Pose2D(x=0.0, y=0.0, yaw_deg=20.0, live=True, samples=50))  # too short
  assert sup.cfg.turn_ms_per_deg == 8


def test_person_at_the_frame_edge_who_vanishes_is_searched_on_that_side_at_once() -> None:
  cfg = PlayConfig(lost_ticks_max=2)
  mem = PlayMemory()
  far_right = {
    "closest_m": 2.5,
    "sectors": {"left": 2.5, "center": 2.5, "right": 2.5},
    "objects": [{"label": "person", "dist_m": 2.5, "bearing": "right"}],  # no cx: "right" is all we know
  }
  empty = {"closest_m": 2.5, "sectors": {"left": 2.5, "center": 2.5, "right": 2.5}, "objects": []}
  plan_follow(far_right, mem, cfg)
  nudge = plan_follow(empty, mem, cfg)
  assert (nudge.cmd, nudge.reason) == ("turn_right", "recover")


def test_person_lost_in_the_middle_of_the_picture_is_chased_then_looked_for() -> None:
  # Real log and simulation: one missed detection used to start a half turn away
  # from a child who was straight ahead.
  cfg = PlayConfig(lost_ticks_max=2, follow_chase_m=2.0, forward_m_per_s=0.3, forward_dur_ms=500)
  mem = PlayMemory()
  ahead = {
    "closest_m": 2.8,
    "sectors": {"left": 3.0, "center": 2.8, "right": 3.0},
    "objects": [{"label": "person", "dist_m": 2.8, "bearing": "center", "cx": 0.05}],
  }
  empty = {"closest_m": 3.0, "sectors": {"left": 3.0, "center": 3.0, "right": 3.0}, "objects": []}
  assert plan_follow(ahead, mem, cfg).reason == "approach"
  reasons = [plan_follow(empty, mem, cfg).reason for _ in range(4)]
  assert reasons == ["lost", "lost", "chase", "chase"]
  # Seen again: back to following.
  assert plan_follow(ahead, mem, cfg).reason == "approach"
  # Something in the way: no blind rolling, look around instead.
  mem2 = PlayMemory()
  plan_follow(ahead, mem2, cfg)
  wall = {"closest_m": 0.5, "sectors": {"left": 0.6, "center": 0.5, "right": 0.6}, "objects": []}
  reasons = [plan_follow(wall, mem2, cfg).reason for _ in range(3)]
  assert reasons == ["lost", "lost", "scan"]


def test_furniture_between_robot_and_person_does_not_make_it_wiggle_for_ever() -> None:
  # Simulation: something 0.75 m away at the edge of the picture, the person
  # straight ahead. The robot turned away, turned back, turned away... for minutes.
  cfg = PlayConfig(follow_avoid_max=3)
  mem = PlayMemory()
  centred = {
    "closest_m": 0.75,
    "sectors": {"left": 1.7, "center": 1.8, "right": 0.76},
    "objects": [{"label": "person", "dist_m": 2.6, "bearing": "center", "cx": 0.0}],
  }
  after_avoid = {
    "closest_m": 1.1,
    "sectors": {"left": 1.3, "center": 2.1, "right": 1.7},
    "objects": [{"label": "person", "dist_m": 2.6, "bearing": "right", "cx": 0.45}],
  }
  reasons = []
  for _ in range(6):
    reasons.append(plan_follow(centred, mem, cfg).reason)
    if reasons[-1] == "blocked":
      break
    reasons.append(plan_follow(after_avoid, mem, cfg).reason)
  assert reasons == ["avoid", "turn_to_person"] * 3 + ["blocked"]
  # In hide and seek, a person in plain sight who cannot be reached is found.
  mem = PlayMemory()
  found = None
  for _ in range(8):
    found = plan_seek(centred, mem, cfg)
    if found.reason == "found":
      break
    plan_seek(after_avoid, mem, cfg)
  assert found is not None and found.reason == "found"


def test_approach_that_gets_no_nearer_stops_pushing() -> None:
  cfg = PlayConfig()
  mem = PlayMemory()
  ahead = {
    "closest_m": 1.85,
    "sectors": {"left": 2.0, "center": 1.86, "right": 2.7},
    "objects": [{"label": "person", "dist_m": 2.4, "bearing": "center", "cx": 0.0}],
  }
  reasons = [plan_follow(ahead, mem, cfg).reason for _ in range(6)]
  assert reasons == ["approach"] * 4 + ["blocked", "approach"]  # then it tries again
  # Getting nearer: keep going.
  mem = PlayMemory()
  reasons = []
  for dist in (3.4, 3.2, 3.0, 2.8, 2.6, 2.4, 2.2):
    scene = {**ahead, "closest_m": dist, "objects": [{"label": "person", "dist_m": dist, "bearing": "center", "cx": 0.0}]}
    scene["sectors"] = {"left": dist, "center": dist, "right": dist}
    reasons.append(plan_follow(scene, mem, cfg).reason)
  assert set(reasons) == {"approach"}


def test_waiting_in_front_of_a_vanished_person_ends() -> None:
  # Robot log, 23 Dec 18:43-18:45: 330 frames of "idle (close)" with nobody in
  # view and a piece of furniture 1.2-1.4 m away. The child had long gone.
  cfg = PlayConfig(follow_stop_m=1.5, close_wait_ticks_max=12, lost_ticks_max=2)
  mem = PlayMemory()
  near = {
    "closest_m": 1.1,
    "sectors": {"left": 1.4, "center": 1.1, "right": 1.4},
    "objects": [{"label": "person", "dist_m": 1.2, "bearing": "center", "cx": 0.0}],
  }
  legs = {"closest_m": 1.2, "sectors": {"left": 1.4, "center": 1.2, "right": 1.4}, "objects": []}
  assert plan_follow(near, mem, cfg).reason == "close"
  reasons = [plan_follow(legs, mem, cfg).reason for _ in range(40)]
  waited = reasons.index("lost")
  assert 12 <= waited <= 16 and set(reasons[:waited]) == {"close"}  # about 4 s, not two minutes
  assert reasons[waited : waited + 2] == ["lost", "lost"]
  assert reasons[waited + 2] in ("chase", "scan", "recover")  # goes looking
  assert "close" not in reasons[waited:]

  # Furniture well behind where the person stood is not "their legs".
  mem = PlayMemory()
  plan_follow(
    {**near, "objects": [{"label": "person", "dist_m": 0.7, "bearing": "center", "cx": 0.0}]}, mem, cfg
  )
  sofa = {"closest_m": 1.4, "sectors": {"left": 1.4, "center": 1.4, "right": 1.4}, "objects": []}
  reasons = [plan_follow(sofa, mem, cfg).reason for _ in range(6)]
  assert reasons == ["close"] * 4 + ["lost", "lost"]  # a second or so, then it looks for them
