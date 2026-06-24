"""
twitch_chat.py — Twitch CHAT as a data signal (NOT OCR).

Chat VELOCITY (messages/sec) is one of the strongest viral indicators on Twitch:
when chat suddenly spams, something happened. We pull the REAL chat (VOD replay
via Twitch's GQL endpoint) rather than OCR-ing the rendered overlay — structured,
clean, timestamped. Per-window features (velocity, hype-keyword ratio, unique
chatters) join the clip fingerprint.

For LIVE, the same per-window featurization applies to messages captured from
Twitch IRC in real time (live capture is a later add; this module does VOD replay).
"""

import re
import socket
import time
import random
import requests
from typing import Any, Dict, List, Tuple

_GQL = "https://gql.twitch.tv/gql"
# Public Twitch WEB client id — required for the GQL VOD-comments endpoint
# (this is the well-known browser client id, not our app client id).
_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"
_HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"

# Hype tokens (whole-word match) — chat reacting hard = a clip moment.
_HYPE = {"lmao", "lmaoo", "lmfao", "lol", "kekw", "omegalul", "pog", "poggers",
         "pogchamp", "omg", "sheesh", "insane", "clip", "clipit", "juicy", "wtf",
         "bruh", "sus", "w", "ww", "fire", "crazy", "nahh", "yo"}


class TwitchChat:
    def __init__(self, timeout: int = 30):
        self.headers = {"Client-ID": _CLIENT_ID}
        self.timeout = timeout

    @staticmethod
    def _video_id(url: str) -> str:
        m = re.search(r"/videos/(\d+)", url)
        return m.group(1) if m else url

    def fetch(self, url: str, start_time: float = 0.0, end_time: float = None,
              max_messages: int = 20000, max_requests: int = 400
              ) -> List[Tuple[float, str, str]]:
        """
        Fetch VOD chat in [start_time, end_time] as (offset_seconds, author, text).

        Paginates by ADVANCING THE OFFSET (each request returns ~20s of chat).
        Cursor pagination is avoided on purpose — Twitch now guards it with an
        "integrity check"; offset requests are not gated. Overlapping messages
        between pages are de-duplicated.
        """
        vid = self._video_id(url)
        msgs: List[Tuple[float, str, str]] = []
        seen = set()
        offset = int(start_time)
        for _ in range(max_requests):
            payload = [{"operationName": "VideoCommentsByOffsetOrCursor",
                        "variables": {"videoID": vid, "contentOffsetSeconds": offset},
                        "extensions": {"persistedQuery": {"version": 1, "sha256Hash": _HASH}}}]
            r = requests.post(_GQL, json=payload, headers=self.headers, timeout=self.timeout)
            r.raise_for_status()
            body = r.json()[0]
            data = (body.get("data") or {}).get("video")
            if not data or not data.get("comments"):
                break
            edges = data["comments"]["edges"]
            if not edges:
                break
            batch_max = offset
            for e in edges:
                node = e["node"]
                t = float(node["contentOffsetSeconds"])
                author = (node.get("commenter") or {}).get("displayName", "")
                text = "".join(f.get("text", "") for f in node["message"]["fragments"])
                key = (t, author, text)
                if key in seen:
                    continue
                seen.add(key)
                if end_time is not None and t > end_time:
                    return msgs
                msgs.append((t, author, text))
                batch_max = max(batch_max, t)
            if len(msgs) >= max_messages or batch_max <= offset:
                break  # max reached, or no forward progress -> stop
            offset = int(batch_max)
            if end_time is not None and offset >= end_time:
                break
        return msgs

    @staticmethod
    def _channel_name(url_or_name: str) -> str:
        m = re.search(r"twitch\.tv/([A-Za-z0-9_]+)", url_or_name)
        return (m.group(1) if m else url_or_name).strip("#").lower()

    def capture_live(self, channel: str, duration_seconds: float) -> List[Tuple[float, str, str]]:
        """
        Capture LIVE chat for `duration_seconds` via anonymous Twitch IRC.

        Live chat is NOT the VOD-replay GQL endpoint — it's a real-time IRC stream.
        We connect read-only (anonymous justinfan nick, no auth), join the channel,
        and timestamp each message by ARRIVAL time relative to capture start (so it
        lines up with a segment recorded over the same wall-clock window). Returns
        (rel_seconds, author, text). Same window_features() applies.
        """
        channel = self._channel_name(channel)
        msgs: List[Tuple[float, str, str]] = []
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2.0)
        try:
            sock.connect(("irc.chat.twitch.tv", 6667))
            sock.send(f"NICK justinfan{random.randint(10000, 99999)}\r\n".encode())
            sock.send(f"JOIN #{channel}\r\n".encode())
            start = time.time()
            buf = ""
            while time.time() - start < duration_seconds:
                try:
                    data = sock.recv(4096).decode("utf-8", errors="ignore")
                except socket.timeout:
                    continue
                if not data:
                    break
                buf += data
                while "\r\n" in buf:
                    line, buf = buf.split("\r\n", 1)
                    if line.startswith("PING"):
                        sock.send(b"PONG :tmi.twitch.tv\r\n")
                        continue
                    if "PRIVMSG" in line:
                        try:
                            prefix, rest = line.split(" PRIVMSG ", 1)
                            author = prefix.split("!", 1)[0].lstrip(":")
                            text = rest.split(":", 1)[1] if ":" in rest else ""
                            msgs.append((time.time() - start, author, text))
                        except (ValueError, IndexError):
                            pass
        finally:
            try:
                sock.close()
            except OSError:
                pass
        return msgs

    @staticmethod
    def window_features(messages: List[Tuple[float, str, str]],
                        start: float, end: float) -> Dict[str, Any]:
        """Chat features for one window [start, end). Velocity is the key signal."""
        win = [m for m in messages if start <= m[0] < end]
        dur = max(1e-6, end - start)
        n = len(win)
        if n == 0:
            return {"chat_present": False, "chat_msg_rate": 0.0, "chat_msg_count": 0,
                    "chat_hype_ratio": 0.0, "chat_unique_chatters": 0}
        hype = sum(1 for _, _, t in win if set(t.lower().split()) & _HYPE)
        chatters = len({a for _, a, _ in win})
        return {
            "chat_present": True,
            "chat_msg_rate": n / dur,          # messages/sec — chat VELOCITY
            "chat_msg_count": n,
            "chat_hype_ratio": hype / n,       # fraction of reacting messages
            "chat_unique_chatters": chatters,
        }
