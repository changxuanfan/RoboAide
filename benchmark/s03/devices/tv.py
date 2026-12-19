"""The living-room television (asset tv_wall_55): S01's Television (remote signals: power, channels, volume, mute) plus what S03's
tasks need of a real set:

- the power key under the bottom bezel (a real spring-loaded part read by its own SpringReturnButton): each press toggles power;
- an on-screen settings menu driven by the remote's menu / up / down / ok / back keys (S03-28: turn subtitles on for the resident,
  read the volume): items SUBTITLES (on/off), VOLUME (ok steps it by 2 up to 20 then back to 6), CLOSE. The OSD
  text shows the open menu with a cursor, otherwise channel and volume (and the subtitles word when subtitles are on).

Observables (besides Television's): menu_open, menu_item, subtitles, key_presses.
"""
from roboaide.behaviors.core import In, Obs, register
from roboaide.behaviors.devices import Television

SUBS, VOL, CLOSE = "Subtitles", "Volume", "Close"       # the menu items (the OSD is rendered on a separate strip)
ON, OFF = ": on", ": off"
MENU = (SUBS, VOL, CLOSE)


@register
class S03Television(Television):
    contract = Television.contract + " Optionally the press count of the power key (SpringReturnButton) as input key."
    inputs = dict(Television.inputs, key=In("observable", "press_count of the power key", required=False))
    params = dict(Television.params, subtitles=(False, "", "subtitles on at the start"))
    observables = dict(Television.observables, menu_open=Obs("bool", "", "the settings menu is open"),
                       menu_item=Obs("str", "", "menu item under the cursor"), subtitles=Obs("bool", "", "subtitles on"),
                       key_presses=Obs("int", "times", "presses of the power key"))

    watch = ("key",)
    _read_if = Television._read_if

    def setup(self, info):
        super().setup(info)
        self.s.update(menu_open=False, menu_item=MENU[0], subtitles=bool(self.p["subtitles"]), key_presses=0, _cur=0, _key0=None)

    def _commands(self, inp):
        cmds = list(super()._commands(inp) or [])
        k = inp.get("key")
        if k is not None:
            k = int(k)
            if self.s["_key0"] is None:
                self.s["_key0"] = k
            while self.s["_key0"] < k:
                self.s["_key0"] += 1
                self.s["key_presses"] += 1
                cmds.append("power")
        # The settings and guide share arrows. Dispatch to the active overlay.
        self._menu_cmds = []
        other = []
        for c in cmds:
            if c == "menu" or (self.s["menu_open"] and c in ("up", "down", "ok", "back")):
                self.s.update(guide="", notice="")
                self._menu_cmds.append(c)
            else:
                if c in ("home", "input", "right", "left") or c.isdigit():
                    self.s["menu_open"] = False
                other.append(c)
        return other

    def step(self, inp, dt):
        out = super().step(inp, dt)
        s = self.s
        mc = getattr(self, "_menu_cmds", [])
        if not s["on"]:
            if s["menu_open"]:
                s["menu_open"] = False
                mc = ["_redraw"]
        for c in mc:
            if c == "menu" and s["on"]:
                s["menu_open"] = not s["menu_open"]
            elif not s["menu_open"]:
                continue
            elif c in ("up", "down"):
                s["_cur"] = (s["_cur"] + (1 if c == "down" else -1)) % len(MENU)
            elif c == "ok":
                item = MENU[s["_cur"]]
                if item == SUBS:
                    s["subtitles"] = not s["subtitles"]
                elif item == VOL:
                    s["volume"] = s["volume"] + 2 if s["volume"] + 2 <= 20 else 6
                else:
                    s["menu_open"] = False
            elif c == "back":
                s["menu_open"] = False
            s.update(command_count=s["command_count"] + 1, last_command=c)
        s["menu_item"] = MENU[s["_cur"]]
        if not mc and out is None:
            return None
        out = dict(out or {})
        if s["on"] and s["menu_open"]:
            out["osd"] = "  ".join(("> " if i == s["_cur"] else "") + f"{m}{ON if m == SUBS and s['subtitles'] else OFF if m == SUBS else ''}"
                                   f"{(': ' + str(s['volume'])) if m == VOL else ''}" for i, m in enumerate(MENU))
        elif s["on"] and not s["guide"] and not s["notice"]:
            out["osd"] = f"CH {s['channel']}  VOL {'MUTE' if s['muted'] else s['volume']}" + ("  " + SUBS if s["subtitles"] else "")
        return out
