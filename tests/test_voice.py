"""Voice mode tests: no microphone, speakers or network needed."""

import array
import math

import httpx2 as httpx
import openai
import pytest

from deskpilot import cli
from deskpilot.voice import VoiceApprover, VoiceIO, is_stop_command, parse_yes_no
from deskpilot.voice.audio import Capture, pcm_to_wav, rms_int16
from deskpilot.voice.stt import GroqWhisper, clean_transcript
from deskpilot.voice.tts import Speaker, first_sentence, speakable


def tone(seconds=1.0, amp=3000, rate=16000):
    a = array.array("h", (int(amp * math.sin(2 * math.pi * 440 * i / rate)) for i in range(int(seconds * rate))))
    return a.tobytes()


class FakeRecorder:
    def __init__(self, captures):
        self.captures = list(captures)
        self.prompts = []

    def capture(self, prompt):
        self.prompts.append(prompt)
        return self.captures.pop(0)


class FakeTranscriber:
    name, model = "fake", "fake-whisper"

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def transcribe(self, wav):
        self.calls += 1
        assert wav.startswith(b"RIFF")
        return self.texts.pop(0)


class FakeSpeaker:
    def __init__(self):
        self.said = []

    def say(self, text, wait=False):
        self.said.append(text)

    def wait(self):
        pass


def speech(seconds=1.0):
    pcm = tone(seconds)
    return Capture(wav=pcm_to_wav(pcm), seconds=seconds, rms=rms_int16(pcm))


@pytest.mark.parametrize("text,expected", [
    ("Yes", True), ("yeah go ahead", True), ("Okay, do it.", True), ("haan", True), ("sure!", True),
    ("No", False), ("don't do that", False), ("yes... no wait", False), ("cancel", False), ("venda", False),
    ("hmm maybe", None), ("", None),
])
def test_parse_yes_no(text, expected):
    assert parse_yes_no(text) is expected


@pytest.mark.parametrize("text,expected", [
    ("stop", True), ("that's all, thanks", True), ("exit", True), ("goodbye", True),
    ("open safari and stop the video that is playing on youtube", False), ("open notes", False),
])
def test_stop_commands(text, expected):
    assert is_stop_command(text) is expected


def test_wav_and_rms():
    pcm = tone(0.5)
    wav = pcm_to_wav(pcm)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert rms_int16(pcm) > 2000 and rms_int16(b"\x00\x00" * 8000) == 0


def test_listen_transcribes_speech():
    out = []
    io = VoiceIO(FakeRecorder([speech()]), FakeTranscriber(["Open Notes"]), echo=out.append)
    assert io.listen() == "Open Notes"
    assert any("You said" in o for o in out)


def test_typing_instead_of_speaking_skips_transcription():
    t = FakeTranscriber([])
    io = VoiceIO(FakeRecorder([Capture(typed="open safari")]), t, echo=lambda m: None)
    assert io.listen() == "open safari" and t.calls == 0


def test_blocked_microphone_is_explained():
    silent = Capture(wav=pcm_to_wav(b"\x00\x00" * 16000), seconds=1.0, rms=0.0)
    io = VoiceIO(FakeRecorder([silent]), FakeTranscriber([]), echo=lambda m: None)
    with pytest.raises(RuntimeError, match="Privacy & Security > Microphone"):
        io.listen()


def test_quiet_audio_retries_then_gives_up():
    quiet = Capture(wav=pcm_to_wav(tone(1, amp=40)), seconds=1.0, rms=rms_int16(tone(1, amp=40)))
    t = FakeTranscriber([])
    out = []
    io = VoiceIO(FakeRecorder([quiet, quiet]), t, echo=out.append)
    assert io.listen() == "" and t.calls == 0
    assert sum("didn't hear" in o for o in out) == 2


def test_voice_approver_yes_no_and_unclear():
    sp = FakeSpeaker()
    io = VoiceIO(FakeRecorder([speech(), speech()]), FakeTranscriber(["um", "yes please"]), echo=lambda m: None)
    assert VoiceApprover(io, sp, echo=lambda m: None).confirm("press command+q") is True
    assert "Approval needed" in sp.said[0] and "didn't catch" in sp.said[1] and sp.said[-1] == "Okay, approved."

    io = VoiceIO(FakeRecorder([Capture(typed="n")]), FakeTranscriber([]), echo=lambda m: None)
    assert VoiceApprover(io, FakeSpeaker(), echo=lambda m: None).confirm("delete file") is False

    io = VoiceIO(FakeRecorder([speech(), speech()]), FakeTranscriber(["what", "huh"]), echo=lambda m: None)
    assert VoiceApprover(io, FakeSpeaker(), echo=lambda m: None).confirm("send email") is False


def test_voice_approver_ask():
    sp = FakeSpeaker()
    io = VoiceIO(FakeRecorder([speech()]), FakeTranscriber(["the work account"]), echo=lambda m: None)
    assert VoiceApprover(io, sp, echo=lambda m: None).ask("Which account?") == "the work account"
    assert sp.said == ["Which account?"]


def test_groq_whisper_request():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = request.content
        return httpx.Response(200, json={"text": " Open TextEdit and type hello "})

    client = openai.OpenAI(api_key="k", base_url="https://api.groq.com/openai/v1/", max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    w = GroqWhisper(client=client, language="ta")
    assert w.transcribe(pcm_to_wav(tone(0.2))) == "Open TextEdit and type hello"
    assert seen["url"].endswith("/audio/transcriptions")
    body = seen["body"]
    assert b'name="model"' in body and b"whisper-large-v3-turbo" in body
    assert b'name="language"' in body and b"ta" in body and b"RIFF" in body


def test_groq_whisper_needs_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqWhisper()


def test_hallucinations_are_dropped():
    assert clean_transcript(" Thank you. ") == "" and clean_transcript("Open Notes") == "Open Notes"


def test_speakable_text():
    text = "**Done!** Opened [Notes](https://x.com). Run `ls` here: https://example.com/a?b=c\n- item"
    assert speakable(text) == "Done! Opened Notes. Run ls here: a link item"
    assert first_sentence("Opening Spotlight now. Then I will type.") == "Opening Spotlight now."
    long = "word " * 200
    assert len(speakable(long, 100)) <= 103


def test_speaker_command_and_disabled_off_mac(monkeypatch):
    s = Speaker(voice="Samantha", rate=180)
    assert s.command("hi") == ["say", "-r", "180", "-v", "Samantha", "--", "hi"]
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no say")))
    Speaker(enabled=False).say("quiet")  # never spawns a process when disabled


def test_cli_voice_loop_end_to_end(monkeypatch, tmp_path):
    """--voice --loop: spoken task -> run -> spoken answer -> 'stop' ends the session."""
    from deskpilot.actions import Action, Kind
    from deskpilot.providers.base import PendingCall, Provider, Turn

    class P(Provider):
        name, model = "scripted", "m"

        def __init__(self):
            self.turns = []

        def start(self, *a):
            self.turns = [Turn(text="Opening TextEdit.", calls=[PendingCall("1", Action(Kind.KEY, keys=["command", "space"]), group="1")]),
                          Turn(text="Typed hello in TextEdit.")]

        def next_turn(self):
            return self.turns.pop(0)

        def submit(self, *a):
            pass

    sp = FakeSpeaker()
    io = VoiceIO(FakeRecorder([speech(), speech()]), FakeTranscriber(["Open TextEdit and type hello", "stop"]),
                 echo=lambda m: None)
    monkeypatch.setattr(cli, "_setup_voice", lambda settings, speak: (io, sp, VoiceApprover(io, sp)))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("DESKPILOT_RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "load_dotenv_if_present", lambda: None)
    monkeypatch.setattr(cli, "create_provider", lambda *a, **k: P())
    monkeypatch.setattr(cli.sys, "platform", "linux")
    assert cli.main(["run", "--voice", "--loop", "--dry-run"]) == 0
    assert sp.said[0] == "What should I do?"
    assert "On it: Open TextEdit and type hello" in sp.said
    assert "Opening TextEdit." in sp.said  # spoken progress
    assert any("Typed hello in TextEdit." in s for s in sp.said)  # spoken answer
    assert sp.said[-1] == "Okay, goodbye."
    assert len(list(tmp_path.glob("*/report.html"))) == 1


def test_listen_command(monkeypatch):
    sp = FakeSpeaker()
    io = VoiceIO(FakeRecorder([speech()]), FakeTranscriber(["testing one two"]), echo=lambda m: None)
    monkeypatch.setattr(cli, "_setup_voice", lambda settings, speak: (io, sp, None))
    monkeypatch.setattr(cli, "load_dotenv_if_present", lambda: None)
    assert cli.main(["listen"]) == 0
    assert sp.said == ["I heard: testing one two"]


def test_focus_wraps_listening_and_is_noop_off_mac():
    from contextlib import contextmanager

    from deskpilot.voice.focus import FocusManager

    import sys

    fm = FocusManager()
    assert fm.enabled is (sys.platform == "darwin")  # real AppKit on macOS, harmless no-op elsewhere
    with fm.terminal_in_front():  # must never fail, even without a GUI session
        pass
    events = []

    class Focus:
        @contextmanager
        def terminal_in_front(self):
            events.append("front")
            yield
            events.append("back")

    class Rec(FakeRecorder):
        def capture(self, prompt):
            events.append("capture")
            return super().capture(prompt)

    io = VoiceIO(Rec([speech()]), FakeTranscriber(["hi"]), echo=lambda m: None, focus=Focus())
    assert io.listen() == "hi"
    assert events == ["front", "capture", "back"]
