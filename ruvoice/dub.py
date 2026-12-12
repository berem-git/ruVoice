"""Конвейер озвучки: извлечь → русский текст → кто говорит → обучить тембр главных → пробы → озвучить →
проверить → (одобрить) → установить.

Все шаги выполняются в одном фоновом потоке по очереди: нейросети делят одну видеокарту.
Ничего не записывается в игру, пока пользователь не одобрил реплики и не нажал «Установить».

Голос персонажа (v2) — три ступени: русская речь от донорского русского образца (без акцента), тембр
персонажа обученной RVC-моделью (главные персонажи), подгонка под оригинал. Эпизодические идут быстрым путём —
клонирование с записи персонажа или донор без тембра (voice_plan). Русский текст — из официальных субтитров;
реплики без субтитров остаются в оригинале (перевод нейросетью — только если включить в настройках).
Контролёр (judge.py) оценивает каждую реплику; плохие переозвучиваются с большим числом вариантов.
"""
import os
import queue
import random
import re
import threading
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from . import adapters, audio, donors
from .engines import rvc_available
from .director import same_words as director_same
from .judge import DRIFT_MARGIN
from .paths import DATA_DIR
from .project import Project

def spoken_line(line):
    """Вариант для записи не меняет субтитры и перевод в проекте."""
    text = (line.get("info") or {}).get("adaptation")
    return {**line, "ru": text} if text else line


DEFAULT_SETTINGS = {
    "speech_source": "auto",     # источник русской речи (ступень 1): auto | ru | custom | silero | omnivoice
    "clone_engine": "auto",      # быстрый путь эпизодических: клонирование с английской записи: auto | ru | voxcpm | omnivoice
    "episodic_mode": "donor",    # эпизодические персонажи: donor — русский донор без акцента (clone — с английской записи, акцент)
    "timbre_level": "deep",      # обучение тембра главных персонажей: всегда максимум (500 эпох); в интерфейсе не выбирается
    "timbre_min_seconds": 120,   # главный персонаж — от стольких секунд речи (и от 12 реплик)
    "preserve_performance": True,
    "effects_mode": "auto",      # auto — эхо и фон по хвосту каждой реплики (acoustics); engine/dry — не накладывать; baked — ниже порог
    "text_source": "official",   # official — официальные русские субтитры; llm — перевести всё нейросетью
    "translate_missing": False,  # реплики без русских субтитров: False — оставить оригинальный голос, True — перевести
    "glossary": "",
    "translator": "auto",        # auto | qwen3-14b | qwen3-8b | qwen3-4b
    "quality": "thorough",       # всегда максимум: 5 вариантов реплики, контролёр выбирает ближайший к голосу персонажа
    "director": True,            # режиссёр (языковая модель) готовит подачу каждой реплики по оригиналу
    "judge": True,               # проверять реплики контролёром
    "autofix": True,             # после контролёра переозвучить проблемные реплики с большим числом вариантов
    "max_speedup": 1.1,          # русская фраза длиннее — ускоряем не более чем на 10 %, остальное остаётся длиннее
    "auto_install": False,       # после подготовки сразу озвучить всю игру и установить без прослушивания
    "after_install": "minimum",  # после установки: minimum — удалить оригиналы, пробы и стенд (их можно вернуть); keep — оставить всё
    "event_gap": 0.3,            # пауза (с) из оригинала после смеха/вздоха перед русской речью
}
SETTINGS_VERSION = 5
# Что пользователь выбирает в студии; остальное — технические настройки, всегда на максимуме качества
USER_SETTINGS = {"glossary", "text_source", "translate_missing", "auto_install"}
REFERENCE_POLICY = 4
DEFAULT_SOURCE = "ru"            # умолчания «auto» — уточняются по стенду движков (спецификация, раздел 8)
DEFAULT_CLONE = "ru"
CANDIDATES = {"fast": 1, "normal": 3, "thorough": 5}
FIX_EXTRA = 3                    # сколько вариантов добавлять при переозвучке проблемной реплики
VOICE_VARIANTS = ["voxcpm", "ru", "custom"]
# Эмоция оригинала → инструкция для CustomVoice (модель понимает естественный язык)
EMOTION_INSTRUCT = {
    "angry": "Speak angrily and sharply, with force and tension in the voice.",
    "happy": "Speak cheerfully and warmly, with a smile in the voice.",
    "sad": "Speak sadly and quietly, with a heavy heart.",
    "fearful": "Speak anxiously, with a trembling, hurried voice.",
    "surprised": "Speak with surprise and excitement.",
    "disgust": "Speak with contempt and disgust.",
    "calm": "Speak calmly and softly.",
    "neutral": "",
}
SAMPLE_CHARS, SAMPLE_LINES = 5, 3
TR_BATCH = 16
TR_CONTEXT = 4                   # предыдущих реплик диалога в подсказке переводчику
PROFILE_LONG = 30.0


JOB_FILE = DATA_DIR / "job.json"   # идущая задача; остаётся, только если процесс умер посреди работы
MAX_RESUMES = 3                    # столько раз подряд продолжаем одну и ту же прерванную задачу


class DubJobs:
    def __init__(self, lib):
        self._style_cache = {}
        self.lib = lib
        self.q: queue.Queue = queue.Queue()
        self.state: dict[str, dict] = {}   # game_id → {task, message, done, total, error, queued}
        self.cancel_flag = threading.Event()
        self.pause_flag = threading.Event()
        self.current: str | None = None
        self._projects: dict[str, Project] = {}
        self._translator = None
        self._resumes = 0
        self._cleanup_lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()
        threading.Thread(target=self._watch_resources, daemon=True).start()

    # --- прерванная задача: продолжить после падения или выключения ---

    def _mark_job(self, gid: str, task: str, kw: dict):
        import json
        try:
            JOB_FILE.write_text(json.dumps({"gid": gid, "task": task, "kw": kw, "at": time.time(), "pid": os.getpid(),
                                            "resumes": self._resumes}, ensure_ascii=False), "utf-8")
        except (OSError, TypeError) as e:
            print(f"job.json: {e}")

    def clear_job(self):
        try:
            JOB_FILE.unlink(missing_ok=True)
        except OSError:
            pass

    def resume_interrupted(self) -> str | None:
        """При запуске: если прошлый процесс умер посреди задачи (остался job.json) — продолжить её.
        Готовое не теряется: озвученные реплики, обученные голоса и подача режиссёра уже сохранены,
        задача продолжает с того места. Больше MAX_RESUMES раз подряд не продолжаем (значит, падает всегда)."""
        import json
        if not JOB_FILE.exists():
            return None
        try:
            job = json.loads(JOB_FILE.read_text("utf-8"))
        except Exception:
            self.clear_job()
            return None
        if job.get("pid") == os.getpid():
            return None
        gid, task = job.get("gid"), job.get("task")
        if not gid or not task or not hasattr(self, f"_do_{task}") or not self.lib.get(gid):
            self.clear_job()
            return None
        n = int(job.get("resumes") or 0) + 1
        if n > MAX_RESUMES:
            print(f"прерванная задача {task} ({gid}) падала {n - 1} раз подряд — больше не продолжаю")
            self.clear_job()
            return None
        self._resumes = n
        when = time.strftime("%H:%M", time.localtime(job.get("at") or time.time()))
        print(f"продолжаю прерванную задачу {task} ({gid}), начатую в {when}; попытка {n}")
        self.enqueue(gid, task, **(job.get("kw") or {}))
        self.state[gid]["message"] = f"Продолжаю прерванную работу (началась в {when})…"
        return task

    def _watch_resources(self):
        """Во время работы — раз в 10 минут память процесса и видеопамять в журнал: если процесс снова
        исчезнет, по последним строкам видно, не кончалась ли память."""
        import sys as _sys
        try:
            import psutil
            proc = psutil.Process()
        except Exception:
            return
        while True:
            time.sleep(600)
            if not self.current:
                continue
            try:
                vm = psutil.virtual_memory()
                line = (f"ресурсы: задача {self.state.get(self.current, {}).get('task')}, ОЗУ процесса "
                        f"{proc.memory_info().rss / 2**30:.1f} ГБ, свободно ОЗУ {vm.available / 2**30:.1f} из {vm.total / 2**30:.0f} ГБ")
                torch = _sys.modules.get("torch")
                if torch is not None and torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    line += f", видеопамять занята {(total - free) / 2**30:.1f} из {total / 2**30:.0f} ГБ"
                print(line, flush=True)
            except Exception:
                pass

    def collect_garbage(self, dry: bool = False) -> dict:
        """Убрать мусор во всех проектах (кроме того, что сейчас в работе) и в кэше; см. cleanup.py."""
        from . import cleanup
        from .project import project_id
        try:
            with self._cleanup_lock:
                busy = {project_id(self.current)} if self.current else set()
                res = cleanup.all_garbage(dry=dry, skip=busy)
        except Exception as e:
            print(f"уборка мусора: {e}")
            return {"bytes": 0, "projects": {}, "fixed_lines": 0}
        if not dry and (res["bytes"] or res["fixed_lines"]):
            print(f"уборка мусора: освобождено {res['bytes'] / 2**30:.2f} ГБ, исправлено реплик без файла: {res['fixed_lines']}")
        return res

    # --- публичное ---

    def project(self, gid: str) -> Project:
        if gid not in self._projects:
            self._projects[gid] = Project(gid)
        return self._projects[gid]

    def settings(self, gid: str) -> dict:
        stored = dict(self.project(gid).get("settings") or {})
        version = stored.get("_v", 0)
        if version < SETTINGS_VERSION:
            drop = {"translate_missing"} if version < 2 else set()
            stored = {k: v for k, v in stored.items() if k in DEFAULT_SETTINGS and k not in drop}
            if version < 5:  # с 5-й версии технические настройки не выбираются: старые значения — к максимуму
                stored = {k: v for k, v in stored.items() if k in USER_SETTINGS}
            stored["_v"] = SETTINGS_VERSION
            self.project(gid).set("settings", stored)
        return {**DEFAULT_SETTINGS, **{k: v for k, v in stored.items() if k in DEFAULT_SETTINGS}}

    def save_settings(self, gid: str, values: dict, user: bool = False):
        """user=True — из студии: принимаются только USER_SETTINGS."""
        if user:
            values = {k: v for k, v in values.items() if k in USER_SETTINGS}
        s = self.settings(gid)
        s.update({k: v for k, v in values.items() if k in DEFAULT_SETTINGS})
        self.project(gid).set("settings", {**s, "_v": SETTINGS_VERSION})
        return s

    def enqueue(self, gid: str, task: str, **kw):
        st = self.state.setdefault(gid, {"task": None, "message": "", "done": 0, "total": 0, "error": None,
                                         "queued": []})
        st["queued"].append(task)
        st["error"] = None
        self.q.put((gid, task, kw))

    # --- пауза, остановка, «остановить и удалить озвучку» ---

    def _pause_flag(self) -> threading.Event:
        flag = getattr(self, "pause_flag", None)
        if flag is None:
            flag = self.pause_flag = threading.Event()
        return flag

    def pause(self, gid: str):
        """Пауза текущей задачи этого проекта: цикл замирает на ближайшей контрольной точке."""
        if self.current == gid:
            self._pause_flag().set()
            self.state.setdefault(gid, {})["paused"] = True

    def resume(self, gid: str):
        self._pause_flag().clear()
        if gid in self.state:
            self.state[gid]["paused"] = False

    def _checkpoint(self) -> bool:
        """Контрольная точка длинного цикла: на паузе ждёт, при отмене возвращает True (цикл выходит)."""
        flag = self._pause_flag()
        while flag.is_set() and not self.cancel_flag.is_set():
            time.sleep(0.2)
        if self.cancel_flag.is_set():
            flag.clear()
            if self.current in self.state:
                self.state[self.current]["paused"] = False
            return True
        return False

    def stop_delete(self, gid: str):
        """Остановить озвучку и удалить то, что озвучено в этом запуске (ранее готовое не трогается)."""
        if self.current == gid and gid in self.state:
            self.state[gid]["purge"] = True
        self.cancel(gid)

    def _purge_run(self, gid: str) -> int:
        """После остановки с флагом purge: реплики этого запуска — обратно в «ждут озвучки», файлы удалить."""
        st = self.state.get(gid)
        if not st:
            return 0
        ids = list(st.get("produced") or [])
        st["produced"] = []
        if not st.pop("purge", False) or not ids:
            return 0
        p = self.project(gid)
        n = 0
        for l in p.lines(ids=ids):
            if l["gen"]:
                try:
                    (p.dir / l["gen"]).unlink(missing_ok=True)
                except OSError as e:
                    print(f"удаление {l['gen']}: {e}")
            previous = (st.get("_previous_audio") or {}).get(l["id"])
            if previous:
                p.update_line(l["id"], **previous)
            else:
                status = "translated" if l["status"] in ("generated", "approved", "rejected", "error") else l["status"]
                p.update_line(l["id"], gen=None, gen_duration=None, status=status, error=None)
            n += 1
        st["message"] = f"Остановлено, озвучка этого запуска удалена ({n} реплик)"
        return n

    def cancel(self, gid: str):
        if self.current == gid:
            self.cancel_flag.set()
            self._pause_flag().clear()
            if gid in self.state:
                self.state[gid]["paused"] = False
            # Не ждать конца долгого шага: убить процесс RVC (обучение) и переводчика —
            # текущая операция завершится ошибкой «остановлено», а уже готовые результаты сохранены
            from .engines import client
            child = getattr(self, "_child", None)
            if child and child.poll() is None:
                try:
                    child.kill()
                except Exception:
                    pass
            threading.Thread(target=lambda: (client.stop(force=True), self._release_translator()), daemon=True).start()
        kept = []
        while not self.q.empty():
            item = self.q.get_nowait()
            if item[0] != gid:
                kept.append(item)
        for item in kept:
            self.q.put(item)
        if gid in self.state:
            self.state[gid]["queued"] = []

    def status(self, gid: str) -> dict:
        st = self.state.get(gid) or {"task": None, "message": "", "done": 0, "total": 0, "error": None,
                                     "queued": []}
        return {**{k: v for k, v in st.items() if not k.startswith("_")},
                "running": self.current == gid, "paused": bool(st.get("paused")) and self.current == gid}

    # --- поток ---

    def _run(self):
        while True:
            gid, task, kw = self.q.get()
            st = self.state[gid]
            with self._cleanup_lock:
                if task in st["queued"]:
                    st["queued"].remove(task)
                st["produced"], st["purge"], st["paused"] = [], False, False
                st["_previous_audio"] = {}
                self.cancel_flag.clear()
                self._pause_flag().clear()
                self.current, st["task"], st["done"], st["total"] = gid, task, 0, 0
            self._mark_job(gid, task, kw)
            try:
                from . import power
                power.apply_priority()
                getattr(self, f"_do_{task}")(gid, **kw)
                if st.get("message") in ("", None) or st["task"] == task and not st.get("_keep_message"):
                    st["message"] = "Остановлено" if self.cancel_flag.is_set() else st.get("message") or "Готово"
            except Exception as e:
                if self._checkpoint():
                    st["error"] = None
                    st["message"] = "Остановлено"
                else:
                    st["error"] = f"{e}"
                    st["message"] = "Ошибка"
                    traceback.print_exc()
            finally:
                if st.get("purge"):
                    try:
                        self._purge_run(gid)
                    except Exception as e:
                        print(f"удаление озвучки запуска: {e}")
                        traceback.print_exc()
                for lid, old in st.pop("_previous_audio", {}).items():
                    p = self.project(gid)
                    current = p.line(lid)
                    if current and (not current["gen"] or Path(current["gen"]) != Path(old["gen"])):
                        try:
                            (p.dir / old["gen"]).unlink(missing_ok=True)
                        except OSError as e:
                            print(f"Удаление прежней озвучки {old['gen']}: {e}")
                if task in {"prepare", "samples", "generate", "judge", "redirect", "train_voice", "install"}:
                    self._tidy_project(gid)
                    if self.q.empty():
                        from . import accent, asr, basevoices, judge, pron, tts
                        for module in (accent, basevoices, tts, asr, pron, judge):
                            try:
                                module.unload()
                            except Exception as e:
                                print(f"Выгрузка модели {module.__name__}: {e}")
                st.pop("_keep_message", None)
                st["task"] = None
                self.current = None
                self._resumes = 0
                self.clear_job()  # задача закончилась сама, с ошибкой или остановлена — продолжать нечего
                if self.q.empty():
                    self._release_translator()
                    for name in ("_orig_cache", "_style_cache", "_orig_stats_cache", "_donor_centres"):
                        getattr(self, name, {}).clear()

    def _tidy_project(self, gid: str):
        from . import cleanup
        from .project import project_id
        path = cleanup.PROJECTS_DIR / project_id(gid)
        try:
            cleanup.project_garbage(path, dry=False)
            cleanup.training_garbage(path.name, dry=False)
        except Exception as e:
            print(f"Уборка проекта «{gid}»: {e}")

    def tidy_idle_project(self, gid: str):
        with self._cleanup_lock:
            if self.current != gid:
                self._tidy_project(gid)

    def _progress(self, gid: str):
        st = self.state[gid]

        def report(message: str, done: int | None = None, total: int | None = None):
            st["message"] = message
            if done is not None:
                st["done"], st["total"] = done, total or 0
        return report

    def _finish(self, gid: str, message: str):
        self.state[gid]["message"] = message
        self.state[gid]["_keep_message"] = True

    def _game(self, gid: str) -> dict:
        g = self.lib.get(gid)
        if not g:
            raise RuntimeError("Игра не найдена в библиотеке")
        return g

    def _adapter(self, gid: str):
        p = self.project(gid)
        a = adapters.by_id(p.get("adapter")) if p.get("adapter") else adapters.for_game(self._game(gid))
        if not a:
            raise RuntimeError("Для этой игры пока нет способа извлечь озвучку")
        return a

    # --- выбор персонажей ---

    def selected(self, p: Project) -> set[str]:
        """Кого озвучивать — всех: единый порядок для всех игр, озвучивается всё, у чего есть русский текст
        (выбор персонажей из интерфейса убран). Старые проекты с выбором или флагом include — сбрасываем."""
        chars = p.characters()
        if p.get("selected_chars") or any(not c["include"] for c in chars):
            p.set("selected_chars", [])
            with p.db() as c:
                c.execute("UPDATE characters SET include=1")
        return {c["id"] for c in chars}

    def set_selected(self, p: Project, chars: list[str]) -> list[str]:
        ids = {c["id"] for c in p.characters()}
        sel = [c for c in dict.fromkeys(chars) if c in ids]
        p.set("selected_chars", sel)
        return sel

    def _in_selection(self, p: Project, lines: list[dict]) -> list[dict]:
        sel = self.selected(p)
        return [l for l in lines if l["char"] in sel]

    # --- профили голоса ---

    def character_profile(self, p: Project, char: str, max_sec: float = PROFILE_LONG,
                          emotion: str | None = None) -> dict | None:
        """Склейка чистых реплик персонажа (~30 с) — по ней считается отпечаток голоса: образец для речи,
        похожесть у контролёра, обычная громкость персонажа. emotion — образец только из реплик с этой
        эмоцией (голос персонажа «в гневе», «в печали»…); None, если таких реплик мало.
        Кэшируется в projects/<id>/profiles."""
        key = f"{char}_{int(max_sec)}" + (f"_{emotion}" if emotion else "")
        cached = (p.get("profiles") or {}).get(key)
        if cached is not None and cached.get("audio") is None:
            return None
        if cached and (p.dir / cached["audio"]).exists():
            return {"audio": str(p.dir / cached["audio"]), "text": cached["text"], "seconds": cached["seconds"]}
        lines = [l for l in p.lines(char=char) if 2.0 <= (l["duration"] or 0) <= 9 and l["status"] != "skipped"]
        if not lines:
            lines = [l for l in p.lines(char=char) if 1.5 <= (l["duration"] or 0) <= 12]
        if emotion:
            emos = self._emotions_for_char(p, char)
            lines = [l for l in lines if emos.get(l["id"], ("neutral", 0))[0] == emotion
                     and emos[l["id"]][1] >= 0.45]
            if len(lines) < 3 or sum(l["duration"] for l in lines) < 8:
                profiles = p.get("profiles") or {}
                profiles[key] = {"audio": None}
                p.set("profiles", profiles)
                return None
            max_sec = min(max_sec, 20.0)
        if not lines:
            return None
        random.Random(42).shuffle(lines)
        lines = lines[:60]
        lines.sort(key=lambda l: -min(l["duration"], 7))  # предпочитаем средние/длинные, но не монологи
        lines = self._most_typical(p, lines)
        parts, texts, total, sr = [], [], 0.0, None
        for l in lines:
            w, lsr = audio.read(p.dir / l["orig"])
            if sr is None:
                sr = lsr
            w = audio.resample(audio.trim_silence(w, lsr), lsr, sr)
            if np.max(np.abs(w)) < 0.02:
                continue
            parts += [w, np.zeros(int(sr * 0.3), dtype=np.float32)]
            texts.append((l["en"] or "").strip())
            total += len(w) / sr + 0.3
            if total >= max_sec:
                break
        if not parts:
            return None
        out = p.dir / "profiles" / f"{_safe(key)}.wav"
        audio.write(out, np.concatenate(parts), sr)
        text = " ".join(t for t in texts if t)
        profiles = p.get("profiles") or {}
        profiles[key] = {"audio": str(out.relative_to(p.dir)), "text": text, "seconds": round(total, 1)}
        p.set("profiles", profiles)
        return {"audio": str(out), "text": text, "seconds": round(total, 1)}

    def _emotions_for_char(self, p: Project, char: str) -> dict[str, tuple[str, float]]:
        """Эмоция каждой реплики персонажа (классификатор на оригинале), кэш в проекте."""
        if not self._judge_ready_quiet():
            return {}
        cache = p.get("emotions") or {}
        lines = [l for l in p.lines(char=char) if 1.0 <= (l["duration"] or 0) <= 12 and l["status"] != "skipped"]
        todo = [l for l in lines if l["id"] not in cache]
        if todo:
            from . import judge
            for l in todo[:600]:
                try:
                    emo, conf = judge.emotion(str(p.dir / l["orig"]))
                except Exception:
                    emo, conf = "neutral", 0.0
                cache[l["id"]] = [emo, round(conf, 2)]
            p.set("emotions", cache)
        return {k: (v[0], v[1]) for k, v in cache.items()}

    @staticmethod
    def _most_typical(p: Project, lines: list[dict]) -> list[dict]:
        """Отсортировать реплики по близости к «среднему» голосу персонажа: так в профиль и в обучение
        не попадают реплики через рацию, крики и записи с шумом. Без модели похожести — порядок не меняется."""
        from . import judge
        if not judge.VE_WEIGHTS.exists() or len(lines) < 4:
            return lines
        try:
            import torch
            from .thirdparty.voice_encoder import VoiceEncoder
            wavs = []
            for l in lines:
                w, sr = audio.read(p.dir / l["orig"])
                wavs.append(audio.resample(w, sr, 16000))
            with judge._lock, torch.no_grad():
                embs = judge._load_ve().embeds_from_wavs(wavs, sample_rate=16000, as_spk=False)
            centroid = VoiceEncoder.utt_to_spk_embed(embs)
            scored = sorted(zip(lines, embs), key=lambda x: -float(np.dot(x[1], centroid)))
            return [l for l, _ in scored]
        except Exception as e:
            print(f"профиль голоса: не удалось оценить реплики ({e})")
            return lines

    def voice_plan(self, p: Project, char: str, rvc: dict | None = None) -> dict:
        """План голоса персонажа (конвейер v2): главный с принятой моделью тембра — русский донор + тембр;
        иначе быстрый путь: клонирование с записи персонажа (episodic_mode=clone) или донор без тембра (donor).
        rvc — модель-кандидат для контроля (timbre.calibrate): план строится так, будто она принята."""
        from . import donors, engines, timbre
        s = self.settings(p.game_id)
        over = (p.get("timbre_override") or {}).get(char)
        row = next((c for c in p.characters() if c["id"] == char), {"id": char, "seconds": 0, "lines": 0})
        tier = timbre.tier(row, s, over)
        plan = {"tier": tier, "source": None, "clone": None, "donor": None, "rvc": None, "timbre": False, "reason": None,
                "speaker": None, "pitch": 0}
        srcs, clns = engines.sources(), engines.cloners()

        def pick(pref, avail, default):
            if pref != "auto" and pref in avail:
                return pref
            return default if default in avail else (avail[0] if avail else None)
        source, clone = pick(s["speech_source"], srcs, DEFAULT_SOURCE), pick(s["clone_engine"], clns, DEFAULT_CLONE)
        plan["clone"] = clone
        if rvc is not None:
            plan["rvc"], plan["timbre"] = rvc, True
        elif tier == "main":
            if not engines.rvc_available():
                plan["reason"] = "перенос тембра не установлен"
            else:
                v, entry = timbre.voice(p, char), timbre.entry(p, char)
                if v:
                    plan["rvc"], plan["timbre"] = v, True
                elif entry and entry.get("val") is not None:
                    plan["reason"] = "модель тембра не прошла контроль"
                else:
                    plan["reason"] = "тембр ещё не обучен"
        else:
            plan["reason"] = "эпизодический персонаж"
        if plan["timbre"] or s["episodic_mode"] == "donor":
            if not source:
                raise RuntimeError("Нет готового движка русской речи: скачайте Qwen-RU в «Система и нейросети»")
            plan["source"] = source
            if source in ("ru", "omnivoice"):
                a = donors.assigned(self, p, char)
                plan["donor"] = {"id": a["id"], "pitch": int(a.get("pitch") or 0)}
                plan["pitch"] = plan["donor"]["pitch"]
            else:
                plan["speaker"] = self._custom_speaker_for(p, char) if source == "custom" else self._silero_speaker_for(p, char)
                plan["pitch"] = self._speaker_pitch(p, char, source, plan["speaker"])
        else:
            if not clone:
                raise RuntimeError("Нет готового движка клонирования голоса: скачайте Qwen-RU в «Система и нейросети»")
            plan["source"] = clone
        return plan

    def line_ref(self, p: Project, line: dict, plan: dict) -> dict:
        """Постоянный образец голоса. Подача задаётся отдельно через текст и параметры реплики."""
        src = plan["source"]
        if plan.get("donor"):
            from . import donors
            donor = donors.by_id(donors.load(), plan["donor"]["id"])
            if not donor:
                raise RuntimeError("Донор персонажа не найден в банке — выберите другого на экране «Голоса»")
            return donors.reference(donor, "calm")
        if plan.get("speaker"):
            return {"speaker": plan["speaker"]}
        prof = self.character_profile(p, line["char"])
        if not prof:
            raise RuntimeError("Не удалось собрать образец голоса персонажа")
        return {"audio": prof["audio"], "text": prof["text"] if src == "omnivoice" else None, "language": "en", "speaker": None}

    @staticmethod
    def _voice_key(plan: dict, ref: dict) -> list:
        """Состав голоса, который можно сравнить после перезапуска и переобучения."""
        model = (plan.get("rvc") or {}).get("pth")
        return [REFERENCE_POLICY, plan["source"], ref.get("donor"), ref.get("speaker"), plan["pitch"],
                Path(model).stat().st_mtime_ns if model else None]

    def _apply_voice(self, p: Project, line: dict, plan: dict, wav, sr: int, note):
        from . import tts
        if plan["timbre"]:
            target = self._target_pitch(p, line)
            generated = audio.f0_median(wav, sr) if target else 0
            shift = plan["pitch"]
            if generated:
                shift = round(float(np.clip(12 * np.log2(target / generated), -12, 12)))
            wav, sr = tts.convert_timbre(wav, sr, plan["rvc"], {"pitch": shift, "auto_pitch": False,
                                                               "index_rate": 0.0, "protect": 0.5})
        return self._apply_note(wav, sr, note)

    def _target_pitch(self, p: Project, line: dict) -> float:
        baseline = self.profile_f0(p, line["char"])
        if not baseline:
            return 0
        original, spread = self._orig_stats(p, line)
        # Сохраняем умеренный подъём голоса в оригинале, а не октавные скачки от шума и криков.
        if not original or not 0.58 < original / baseline < 1.72:
            return baseline
        limit = 4 if 0.5 <= spread <= 5 else 2
        return float(np.clip(original, baseline * 2 ** (-limit / 12), baseline * 2 ** (limit / 12)))

    def _silero_speaker_for(self, p: Project, char: str) -> str:
        """Диктор Silero под персонажа: по полу (высота голоса) и отпечатку."""
        from . import basevoices, judge
        f0 = self.profile_f0(p, char)
        gender = ("male" if f0 < 165 else "female") if f0 else None
        prof = self.character_profile(p, char)
        emb = judge.speaker_embed([prof["audio"]]) if prof and judge.VE_WEIGHTS.exists() else None
        return basevoices.pick_for(emb, gender)

    SPEAKER_PICK_VERSION = 3  # 3: высота голоса через pyin; 2: сначала высота голоса, потом отпечаток (раньше мужчинам доставался женский диктор)

    def _speaker_pitch(self, p: Project, char: str, source: str, speaker: str) -> int:
        """Постоянный сдвиг высоты (полутоны) от готового диктора к персонажу для переноса тембра; кэш в проекте."""
        cache = p.get("pitch_shift") or {}
        key = f"{source}:{speaker}:{char}"
        if key not in cache:
            from . import basevoices, donors
            shift = 0
            try:
                clip = (basevoices.CLIPS_DIR / "custom" / f"{speaker}.wav") if source == "custom" \
                    else Path(basevoices.reference_clip(speaker, False)["audio"])
                sw, ssr = audio.read(clip)
                shift = donors.pitch_shift(self.profile_f0(p, char), audio.f0_median(sw, ssr))
            except Exception as e:
                print(f"сдвиг высоты для «{char}» не вычислен: {e}")
            cache[key] = shift
            p.set("pitch_shift", cache)
        return int(cache[key])

    def _custom_speaker_for(self, p: Project, char: str) -> str:
        """Готовый диктор CustomVoice, ближайший к голосу персонажа: сначала по высоте голоса, затем по отпечатку."""
        from . import basevoices, judge, tts
        if p.get("speaker_pick_v") != self.SPEAKER_PICK_VERSION:  # выбор старой логикой — пересобрать
            p.set("custom_speakers", None)
            p.set("pitch_shift", None)
            p.set("speaker_pick_v", self.SPEAKER_PICK_VERSION)
        chosen = (p.get("custom_speakers") or {}).get(char)
        spks = tts.custom_speakers()
        if chosen in spks:
            return chosen
        clips_dir = basevoices.CLIPS_DIR / "custom"
        clips_dir.mkdir(parents=True, exist_ok=True)
        embs = {}
        for spk in spks:
            path = clips_dir / f"{spk}.wav"
            if not path.exists():
                (wav, sr), = tts.synthesize("custom", [basevoices.TEXT_SHORT], [{"speaker": spk}], [20.0], {})
                audio.write(path, audio.resample(wav, sr, 24000), 24000)
            embs[spk] = judge.speaker_embed([str(path)]) if judge.VE_WEIGHTS.exists() else None
        prof = self.character_profile(p, char)
        if prof and all(e is not None for e in embs.values()):
            # Сначала высота голоса: отпечаток VoiceEncoder почти не различает мужской и женский голос
            # Поэтому берём дикторов в пределах ±35 %
            # по высоте (если таких нет — трёх ближайших) и среди них самого похожего по отпечатку
            pe = judge.speaker_embed([prof["audio"]])
            pw, psr = audio.read(prof["audio"])
            target_f0 = audio.f0_median(pw, psr)
            f0s = {}
            for spk in spks:
                cw, csr = audio.read(clips_dir / f"{spk}.wav")
                f0s[spk] = audio.f0_median(cw, csr)
            pool = spks
            if target_f0 and all(f0s.values()):
                near = [sp for sp in spks if 0.65 <= f0s[sp] / target_f0 <= 1.35]
                pool = near or sorted(spks, key=lambda sp: abs(np.log(f0s[sp] / target_f0)))[:3]
            chosen = max(pool, key=lambda sp: float(np.dot(embs[sp], pe)))
            print(f"диктор для «{char}»: {chosen} (голос {target_f0:.0f} Гц, диктор {f0s.get(chosen, 0):.0f} Гц)")
        else:
            chosen = spks[0]
        cs = p.get("custom_speakers") or {}
        cs[char] = chosen
        p.set("custom_speakers", cs)
        return chosen

    def _take(self, gid: str) -> int:
        """Номер прогона проб («переделать пробы» = другой прогон с другими случайными зёрнами)."""
        return int(self.project(gid).get("voice_variant") or 0)

    def variant_info(self, gid: str) -> dict:
        """Какие движки сейчас выбраны: источник русской речи (донор) и клонировщик быстрого пути."""
        from . import engines
        s = self.settings(gid)
        srcs, clns = engines.sources(), engines.cloners()

        def pick(pref, avail, default):
            if pref != "auto" and pref in avail:
                return pref
            return default if default in avail else (avail[0] if avail else None)
        source = pick(s["speech_source"], srcs, DEFAULT_SOURCE)
        return {"index": self._take(gid) + 1, "source": source, "clone": pick(s["clone_engine"], clns, DEFAULT_CLONE),
                "engine": source}

    # --- шаги ---

    def _do_extract(self, gid: str):
        game, p = self._game(gid), self.project(gid)
        a = adapters.for_game(game)
        if not a:
            raise RuntimeError("Для этой игры пока нет способа извлечь озвучку")
        p.set("adapter", a.id)
        p.set("game_name", game["name"])
        p.set("profiles", {})
        n = a.extract(p, game, self._progress(gid))
        if n == 0:
            p.set("extracted_at", None)
            raise RuntimeError("Реплик не найдено. Похоже, звук этой игры упакован в архивы движка — "
                               "такой формат пока не поддерживается")
        p.set("extracted_at", time.time())
        self._finish(gid, f"Найдено реплик: {n}")

    def _needs_llm(self, gid: str) -> bool:
        """Нужна ли языковая модель для текста: по настройке — или когда у игры нет русского текста вовсе
        (иначе озвучивать было бы нечего: «локализуем всё, что получится»)."""
        s = self.settings(gid)
        if s["text_source"] == "llm" or bool(s["translate_missing"]):
            return True
        st = self.project(gid).stats()
        return bool(st["total"]) and not st["with_official"]

    def _do_subtitles(self, gid: str):
        """Официальные русские субтитры к репликам без текста — для любой игры (subtitles.py).

        Пул пар «английский → русский» даёт адаптер (RE Engine — из .msg) или находит сам поиск по текстовым
        файлам игры. Английская речь реплик распознаётся (Whisper), и каждая получает строку, совпадающую со
        сказанным; распознанное сохраняется в info.sub.heard."""
        from . import asr, subtitles, tts
        p, report = self.project(gid), self._progress(gid)
        rows = subtitles.load_pool(p)
        if rows is None and not p.get("subtitles_scanned"):
            game = self.lib.get(gid) or {}
            root = Path(game.get("path") or "")
            if root.is_dir():
                report("Ищу субтитры в файлах игры…")
                found = subtitles.harvest(root, report)
                kept = subtitles.save_pool(p, found) if found else 0
                p.set("subtitles_scanned", {"at": time.time(), "rows": kept})
                rows = subtitles.load_pool(p) if kept else []
        if not rows:
            return
        todo = [l for l in p.lines() if not l["ru_official"] and l["status"] != "skipped"]
        if not todo:
            return
        need = [l for l in todo if not l["en"]]
        if need:
            tts.unload()
            from . import power
            for i in range(0, len(need), 16):
                if self._checkpoint():
                    return
                chunk = need[i:i + 16]
                report(f"Субтитры: слушаю английскую речь {i}/{len(need)}", i, len(need))
                for l, t in zip(chunk, asr.transcribe([str(p.dir / l["orig"]) for l in chunk], language="english",
                                                      batch_size=power.batch(8))):
                    if len(t.strip(" .,!?-…")) < 2:
                        p.update_line(l["id"], status="skipped", en="", error="Нет речи")
                    else:
                        p.update_line(l["id"], en=t.strip())
            asr.unload()
        report("Субтитры: сопоставляю реплики со строками игры…")
        m = subtitles.Matcher(rows)
        matched = 0
        for l in p.lines(ids=[l["id"] for l in todo]):
            if not l["en"] or l["status"] == "skipped":
                continue
            row, score = m.match(l["en"])
            if row and score >= subtitles.MIN_SCORE:
                info = dict(l["info"] or {})
                info["sub"] = {"key": row["key"], "score": round(score, 3), "heard": l["en"]}
                p.update_line(l["id"], en=row["en"], ru_official=row["ru"], info=info)
                matched += 1
        print(f"субтитры: сопоставлено {matched} из {len(todo)} реплик (строк в пуле {len(rows)})")
        report(f"Субтитры: русский текст найден для {matched} из {len(todo)} реплик")

    def _do_transcribe(self, gid: str, force: bool = False):
        """Распознать оригинальную речь — нужно только переводчику. Когда реплики без субтитров остаются
        в оригинале, распознавание пропускается (на большой игре это часы работы)."""
        from . import asr, tts
        p, report = self.project(gid), self._progress(gid)
        if not force and not self._needs_llm(gid):
            return
        todo = self._in_selection(p, [l for l in p.lines() if not l["en"] and l["status"] != "skipped"])
        if not self.settings(gid)["text_source"] == "llm":
            todo = [l for l in todo if not l["ru_official"]]
        if not todo:
            return
        tts.unload()
        from . import power
        report("Загрузка модели распознавания речи…")
        for i in range(0, len(todo), 16):
            if self._checkpoint():
                return
            chunk = todo[i:i + 16]
            report(f"Распознавание речи: {i}/{len(todo)}", i, len(todo))
            t0 = time.time()
            texts = asr.transcribe([str(p.dir / l["orig"]) for l in chunk], language=None,
                                   batch_size=power.batch(8))
            power.pause(time.time() - t0)
            for l, t in zip(chunk, texts):
                if len(t.strip(" .,!?-…")) < 2:
                    p.update_line(l["id"], status="skipped", en="", error="Нет речи")
                else:
                    p.update_line(l["id"], en=t)
        asr.unload()

    def _translator_for(self, gid: str):
        from . import accel, translate
        key = self.settings(gid)["translator"]
        if key == "auto":
            info = accel.info()
            key = translate.pick_model(info["vram_gb"] if info["device"] == "cuda" else 0)
        if self._translator and self._translator.model_key == key:
            return self._translator
        self._release_translator()
        self._translator = translate.Translator(key, gpu=True)
        return self._translator

    def _release_translator(self):
        if self._translator:
            self._translator.close()
            self._translator = None

    def _do_translate(self, gid: str, ids: list[str] | None = None, force: bool = False):
        from . import translate, tts
        p, report, s = self.project(gid), self._progress(gid), self.settings(gid)
        lines = p.lines(ids=ids) if ids else self._in_selection(p, p.lines())
        lines = [l for l in lines if l["status"] != "skipped" and (force or l["ru_source"] != "user")
                 and (force or ids or not l["ru"])]
        need_llm = []
        for l in lines:
            if _is_sfx_text(l["en"]) or (not l["en"] and _is_sfx_text(l["ru_official"])):
                p.update_line(l["id"], status="skipped", error="Ремарка/крик, а не речь — остаётся оригинал")
            elif s["text_source"] == "official" and l["ru_official"]:
                p.update_line(l["id"], ru=_clean_ru(l["ru_official"]), ru_source="official",
                              status="translated" if l["status"] in ("new", "translated", "error") else l["status"])
            elif l["en"] and self._needs_llm(gid):
                need_llm.append(l)
            elif not l["ru"]:
                p.update_line(l["id"], status="skipped",
                              error="Нет русских субтитров — остаётся оригинальный голос")
        if not need_llm or self.cancel_flag.is_set():
            return
        tts.unload()
        report("Запуск модели перевода…")
        tr = self._translator_for(gid)
        names = {c["id"]: c["name"] for c in p.characters()}
        glossary = translate.parse_glossary(s["glossary"])
        cards = self._character_cards(p, tr, {l["char"] for l in need_llm}, names, report)
        # Реплики в порядке файлов игры ≈ порядок диалога: переводчик видит предыдущие реплики
        order = sorted((l for l in p.lines() if l["status"] != "skipped"), key=lambda l: l["id"])
        pos = {l["id"]: i for i, l in enumerate(order)}
        ru_now = {l["id"]: l["ru"] for l in order if l["ru"]}
        need_llm.sort(key=lambda l: l["id"])
        for i in range(0, len(need_llm), TR_BATCH):
            if self._checkpoint():
                return
            chunk = need_llm[i:i + TR_BATCH]
            report(f"Перевод: {i}/{len(need_llm)}", i, len(need_llm))
            first = pos.get(chunk[0]["id"], 0)
            context = [{"speaker": names.get(l["char"], l["char"]), "text": l["en"] or "", "ru": ru_now.get(l["id"], "")}
                       for l in order[max(0, first - TR_CONTEXT):first] if l["en"] or ru_now.get(l["id"])]
            t0 = time.time()
            result = tr.translate([{"id": l["id"], "speaker": names.get(l["char"], l["char"]), "text": l["en"]}
                                   for l in chunk], glossary, p.get("game_name", ""), context=context,
                                  cards={names.get(l["char"], l["char"]): cards[l["char"]]
                                         for l in chunk if cards.get(l["char"])})
            from . import power
            power.pause(time.time() - t0)
            for l in chunk:
                if l["id"] in result:
                    ru_now[l["id"]] = result[l["id"]]
                    p.update_line(l["id"], ru=result[l["id"]], ru_source="llm",
                                  status="translated" if l["status"] in ("new", "error", "translated")
                                  else l["status"])
        report(f"Перевод: {len(need_llm)}/{len(need_llm)}", len(need_llm), len(need_llm))

    def _character_cards(self, p: Project, tr, chars: set[str], names: dict, report) -> dict[str, str]:
        """Карточки персонажей (пол, возраст, манера речи, ты/вы) — переводчик согласует род глаголов
        и обращение. Составляет сама языковая модель по типичным репликам; кэш в проекте."""
        cards = dict(p.get("cards") or {})
        todo = [c for c in chars if c and c not in cards]
        if not todo:
            return cards
        report("Переводчик знакомится с персонажами…")
        items = []
        for c in todo:
            lines = [l for l in p.lines(char=c) if l["en"] and l["status"] != "skipped"]
            if len(lines) < 2:
                cards[c] = ""
                continue
            random.Random(7).shuffle(lines)
            items.append({"name": names.get(c, c), "key": c, "lines": [l["en"] for l in lines[:12]]})
        for i in range(0, len(items), 8):
            if self._checkpoint():
                return cards
            got = tr.describe_characters(items[i:i + 8], p.get("game_name", ""))
            for it in items[i:i + 8]:
                cards[it["key"]] = got.get(it["name"], "")
        p.set("cards", cards)
        return cards

    def _do_screen(self, gid: str):
        """Отсев по звуку: реплики с текстом, где на самом деле смех, кашель, крик, дыхание, а не речь,
        остаются в оригинале (нейросеть их не воспроизводит, а текстовая ремарка есть не всегда)."""
        from . import judge, models, tts
        if not models.path("judge-events"):
            return
        p, report = self.project(gid), self._progress(gid)
        lines = self._in_selection(p, [l for l in p.lines(status="translated") if l["ru"] and "speech" not in (l["info"] or {})])
        if not lines:
            return
        tts.unload()
        from . import power
        report("Проверка: где речь, а где смех и крики…")
        for i in range(0, len(lines), 16):
            if self._checkpoint():
                return
            chunk = lines[i:i + 16]
            report(f"Отсев неречевых реплик: {i}/{len(lines)}", i, len(lines))
            t0 = time.time()
            try:
                scores = judge.speech_scores([str(p.dir / l["orig"]) for l in chunk], batch_size=power.batch(8))
            except Exception as e:
                print(f"отсев по звуку не удался: {e}")
                return
            power.pause(time.time() - t0)
            for l, (speech, ev) in zip(chunk, scores):
                info = dict(l["info"] or {})
                info["speech"] = round(speech, 2)
                letters = len(re.sub(r"[^А-Яа-яЁёA-Za-z]", "", l["ru"] or ""))
                # речь в оригинале AST оценивает 0.6–0.9, крики и стоны — около 0; длинную реплику
                # с настоящим текстом («Мелодия… она зовёт меня…» шёпотом) по звуку не отбрасываем
                if speech < 0.1 and ((l["duration"] or 0) < 4 or letters <= 8):
                    what = ev[0] if ev else "не речь (крик, стон, дыхание)"
                    p.update_line(l["id"], info=info, status="skipped",
                                  error=f"По звуку это {what} — остаётся оригинал")
                else:
                    p.update_line(l["id"], info=info)
        judge.unload()

    # --- озвучка ---

    # --- стабильность голоса: «русский голос» персонажа ---

    def _uses_timbre(self, p: Project, char: str) -> bool:
        """Идёт ли персонаж сейчас с обученным тембром (главный, модель принята, среда RVC на месте)."""
        from . import engines, timbre
        if not engines.rvc_available() or timbre.voice(p, char) is None:
            return False
        row = next((c for c in p.characters() if c["id"] == char), {"id": char, "seconds": 0, "lines": 0})
        return timbre.tier(row, self.settings(p.game_id), (p.get("timbre_override") or {}).get(char)) == "main"

    def _ru_voice(self, p: Project, char: str, with_timbre: bool | None = None,
                  reference: dict | None = None) -> tuple[np.ndarray | None, float | None]:
        """«Русский голос» персонажа для контролёра: фиксированный центр ECAPA после контроля тембра
        (timbre.calibrate) — только пока персонаж идёт с этим тембром; иначе отпечаток оригинального профиля,
        порог дрейфа — по накопленным сходствам."""
        from . import judge
        if not judge.ecapa_ready():
            return None, None
        if with_timbre is None:
            with_timbre = self._uses_timbre(p, char)
        if not with_timbre and reference and reference.get("donor"):
            cache = getattr(self, "_donor_centres", None)
            if cache is None:
                cache = self._donor_centres = {}
            path = reference["audio"]
            if path not in cache:
                cache[path] = judge.ecapa_embed([path])[0]
            return cache[path], 0.50
        all_rv = p.get("ru_voice") or {}
        rv = all_rv.get(char)
        if rv and rv.get("e") and rv.get("fixed") and with_timbre:
            e = np.asarray(rv["e"], dtype=np.float32)
            return e / (np.linalg.norm(e) + 1e-9), max(0.50, rv.get("floor") or 0)
        prof_rv = rv.get("profile") if rv and rv.get("fixed") else rv  # у фиксированного центра профиль лежит рядом
        if prof_rv and prof_rv.get("e"):
            e = np.asarray(prof_rv["e"], dtype=np.float32)
            sims = prof_rv.get("sims") or []
            floor = max(0.50, float(np.median(sims)) - DRIFT_MARGIN) if len(sims) >= 6 else 0.50
            return e / (np.linalg.norm(e) + 1e-9), floor
        prof = self.character_profile(p, char)
        if not prof:
            return None, None
        e = judge.ecapa_embed([prof["audio"]])[0]
        entry = {"e": e.tolist(), "n": 0, "sims": [], "seed": "original"}
        if rv and rv.get("fixed"):
            rv["profile"] = entry
        else:
            all_rv[char] = entry
        p.set("ru_voice", all_rv)
        return e, 0.50

    def _ru_voice_note(self, p: Project, char: str, sim: float, with_timbre: bool | None = None):
        """Сходство принятой реплики с центром — только для порога дрейфа; сам центр не двигается."""
        all_rv = p.get("ru_voice") or {}
        rv = all_rv.get(char)
        if not rv:
            return
        if with_timbre is None:
            with_timbre = self._uses_timbre(p, char)
        target = rv if (with_timbre or not rv.get("fixed")) else rv.setdefault("profile", {"e": None, "n": 0, "sims": []})
        target["sims"] = (target.get("sims") or [])[-80:] + [round(float(sim), 3)]
        all_rv[char] = rv
        p.set("ru_voice", all_rv)

    # --- режиссёр подачи ---

    def _director_ready(self, gid: str) -> bool:
        from . import translate
        return bool(self.settings(gid)["director"]) and any(translate._model_path(k) for k in translate.MODELS)

    def _do_direct(self, gid: str, lines: list[dict], force: bool = False):
        """Режиссёр: по оригинальной реплике (английский текст, эмоция, громкость, темп, паузы, смех) готовит
        русскую строку к произнесению (пунктуация) и короткое указание, как играть. Слова не меняются."""
        from . import asr, director, judge, tts
        p, report = self.project(gid), self._progress(gid)
        todo = [l for l in lines if force or not (l["info"] or {}).get("delivery")]
        if not todo:
            return
        tts.unload()
        need_en = [l for l in todo if not l["en"]]
        if need_en:
            report(f"Режиссёр: слушаю оригинал ({len(need_en)} реплик)…")
            from . import power
            for i in range(0, len(need_en), 32):
                if self._checkpoint():
                    return
                chunk = need_en[i:i + 32]
                report(f"Режиссёр: слушаю оригинал {i}/{len(need_en)}", i, len(need_en))
                for l, t in zip(chunk, asr.transcribe([str(p.dir / l["orig"]) for l in chunk], language=None,
                                                      batch_size=power.batch(8))):
                    l["en"] = t.strip()
                    p.update_line(l["id"], en=l["en"])
            asr.unload()
        # что слышно в оригинале — для всех реплик сразу (модели оценки звука, потом языковая модель: вместе они
        # в видеопамять не помещаются). Храним здесь, а не только в _style_cache: тот держит 2000 последних,
        # и в большой игре режиссёр остался бы без описания оригинала у большинства реплик
        styles: dict[str, dict] = {}
        for i, l in enumerate(todo):
            if self._checkpoint():
                return
            if i % 100 == 0:
                report(f"Режиссёр: что слышно в оригинале {i}/{len(todo)}", i, len(todo))
            if (p.id, l["id"]) not in self._style_cache:
                self._style_params(p, l, "ru")
            styles[l["id"]] = self._style_cache.get((p.id, l["id"]))
        judge.unload()
        names = {c["id"]: c["name"] for c in p.characters()}
        order = sorted(p.lines(), key=lambda x: x["id"])
        pos = {x["id"]: k for k, x in enumerate(order)}
        tr = self._translator_for(gid)
        done = 0
        edge_table = p.get("edges") or {}
        todo.sort(key=lambda l: l["id"])
        for i in range(0, len(todo), 12):
            if self._checkpoint():
                return
            chunk = todo[i:i + 12]
            report(f"Режиссёр: подача реплик {i}/{len(todo)}", i, len(todo))
            items = []
            for l in chunk:
                k = pos.get(l["id"], 0)
                prev = [f"{names.get(x['char'], x['char'])}: {x['ru'] or ''}" for x in order[max(0, k - 2):k] if x["ru"]]
                edges = edge_table.get(l["id"]) or {}
                items.append({"id": l["id"], "speaker": names.get(l["char"], l["char"]), "en": l["en"], "ru": l["ru"],
                              "heard": director.describe_orig(styles.get(l["id"]), edges.get("events")),
                              "prev": prev})
                seconds = l.get("duration") or 0
                if seconds > 0 and len(re.findall("[аеёиоуыэюя]", l["ru"], re.I)) > 5 * seconds:
                    items[-1]["seconds"] = round(seconds, 2)
            got = director.direct(tr, items, p.get("game_name", ""), p.get("cards") or {})
            for l in chunk:
                d = got.get(l["id"])
                if d:
                    info = dict(l["info"] or {})
                    info["delivery"] = d
                    info["style"] = styles.get(l["id"])
                    l["info"] = info
                    p.update_line(l["id"], info=info)
                    done += 1
        self._release_translator()
        report(f"Режиссёр: подача готова для {done} реплик")

    # --- контролёр → план доработки ---

    def _fix_plan(self, line: dict) -> dict:
        """По диагнозу контролёра — конкретные изменения для переозвучки и человеческое описание плана."""
        j = (line["info"] or {}).get("judge") or {}
        codes = [x["code"] for x in j.get("problems") or []]
        prev = (line["info"] or {}).get("fix") or {}
        rnd = int(prev.get("round") or 0) + 1
        plan = {"round": rnd, "problems": codes, "extra": 3, "temperature": None,
                "max_speedup": None, "steps": []}
        if "words" in codes or "short" in codes or "empty" in codes:
            plan.update(temperature=0.6, extra=4)
            plan["steps"].append("чётче и без пропусков: меньше случайности, больше вариантов")
        if "drift" in codes or "voice" in codes or "pitch" in codes:
            plan.update(temperature=min(plan["temperature"] or 0.65, 0.65), extra=5, director=True)
            plan["steps"].append("сохранить тембр и обычную высоту персонажа; подачу менять паузами и пунктуацией")
        if "accent" in codes:
            from . import pron
            plan.update(temperature=min(plan["temperature"] or 0.6, 0.6), extra=5, director=True, relax_stress=True)
            words = pron.describe({"words": j.get("pron_words")})
            plan["steps"].append("чистое русское произношение" + (f" ({words})" if words else "")
                                 + ": меньше случайности, выбор варианта по чистоте произношения")
        if "flat" in codes and not {"accent", "drift", "pitch"}.intersection(codes):
            plan.update(temperature=0.9, extra=max(plan["extra"], 4), director=True)
            plan["steps"].append("сыграть живее, как в оригинале")
        if "over" in codes:
            plan.update(temperature=0.65, extra=max(plan["extra"], 3), director=True)
            plan["steps"].append("сыграть спокойнее, как в оригинале")
        if "fast" in codes:
            plan["max_speedup"] = 1.18
            plan["steps"].append("уложиться во время: допустимое ускорение до ×1.18")
        if not plan["steps"]:
            plan["steps"].append("больше вариантов на выбор")
        plan["plan"] = f"Доработка {rnd}: " + "; ".join(plan["steps"])
        return plan

    def _judge_ready(self, gid: str) -> bool:
        from . import judge
        return self.settings(gid)["judge"] and judge.VE_WEIGHTS.exists()

    def _do_generate(self, gid: str, ids: list[str] | None = None, fix: bool = False):
        """Озвучить реплики (ids — только эти). fix — переозвучка проблемных по плану контролёра (info["fix"]):
        больше вариантов, другие параметры. Прежнюю запись заменяем только при улучшении оценки.

        Конвейер v2: у каждого персонажа свой план (voice_plan) — русская речь донорским голосом и обученный
        тембр у главных, клонирование с записи у эпизодических. Зёрна детерминированы (line_seed): повторная
        озвучка даёт тот же результат. Из вариантов выбирается ближайший к «русскому голосу» персонажа
        (фиксированный центр ECAPA после контроля тембра) и чистый по-русски (pron.py — слышит акцент).
        Подачу задаёт режиссёр (пунктуация + указание) по оригиналу."""
        from . import accel, asr, judge, pron, tts
        accel.require_gpu()
        self._ensure_originals(gid)
        p, report, s = self.project(gid), self._progress(gid), self.settings(gid)
        if ids:
            lines = [l for l in p.lines(ids=ids) if l["ru"] and l["status"] != "skipped"]
        else:
            lines = self._in_selection(p, [l for l in p.lines(status="translated,generated,approved,error") if l["ru"]])
        if not lines:
            report("Нет реплик для озвучки: сначала нужен русский текст")
            return
        self._release_translator()
        asr.unload()
        base_cand = CANDIDATES.get(s["quality"], 3)
        use_judge = self._judge_ready(gid)
        info = accel.info()
        inline_asr = use_judge and info["device"] == "cuda" and (info["vram_gb"] or 0) >= 10
        gpu_memory = info["vram_gb"] or 0
        candidate_batch = 2 if info["device"] == "cuda" and gpu_memory < 10 else (5 if gpu_memory >= 24 else 3)
        use_ecapa = judge.ecapa_ready()
        use_pron = use_judge and inline_asr and pron.ready()
        take = self._take(gid)
        report("Планы голосов персонажей…")
        chars = {l["char"]: l for l in lines}
        plans = {}
        refs, voice_keys = {}, {}
        for c, line in chars.items():
            try:
                if self.cancel_flag.is_set():
                    return
                plan = (self._checked_voice_plan(gid, p, c) if use_judge and not fix
                        else self.voice_plan(p, c))
                ref = self.line_ref(p, line, plan)
                voice_keys[c] = self._voice_key(plan, ref)
                plans[c], refs[c] = plan, ref
            except Exception as e:
                print(f"план голоса «{c}»: {e}")
                for l in lines:
                    if l["char"] == c:
                        p.update_line(l["id"], status=l["status"] if l["gen"] else "error", error=f"План голоса: {str(e)[:250]}")
        lines = [l for l in lines if l["char"] in plans]
        if not ids:
            lines = [l for l in lines if l["status"] in ("translated", "error") or not l["gen"]
                     or (l["info"] or {}).get("voice_key") != voice_keys[l["char"]]]
        if not lines:
            report("Ни для одного персонажа не удалось составить план голоса")
            return
        if not fix:
            included = {l["id"] for l in lines}
            for old in p.lines(status="generated,approved"):
                char = old["char"]
                if (old["id"] not in included and old["ru"] and char in plans and
                        (old["info"] or {}).get("voice_key") != voice_keys[char]):
                    lines.append(old)
            if self._director_ready(gid):
                tts.unload()
                judge.unload()
                pron.unload()
                self._do_direct(gid, [spoken_line(l) for l in lines])
                lines = p.lines(ids=[l["id"] for l in lines])
                if self._checkpoint():
                    return
        lines = [spoken_line(l) for l in lines]
        profiles = {}
        if use_judge:
            for c in chars:
                if plans.get(c, {}).get("donor") and not plans[c]["timbre"]:
                    continue  # Этот голос проверяется относительно диктора через ECAPA.
                prof = self.character_profile(p, c)
                if prof:
                    profiles[c] = judge.speaker_embed([prof["audio"]])
        # Персонажи подряд (модель речи и тембр грузятся один раз), главные — первыми: если озвучку остановить
        # на полпути, в игре уже будут главные герои, а не безымянные группы
        weight = {c["id"]: -(c["lines"] or 0) for c in p.characters()}
        lines.sort(key=lambda l: (weight.get(l["char"], 0), l["char"] or "", l["id"]))
        p.gen_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        from . import power
        batch = power.batch(2)
        last_pos = {}
        for pos, l in enumerate(lines):
            last_pos[l["char"]] = pos
        notes = p.get("char_notes") or {}
        for i in range(0, len(lines), batch):
            batch_started = time.time()
            if self._checkpoint():
                return
            chunk = lines[i:i + batch]
            eta = ""
            if i:
                left = (time.time() - started) / i * (len(lines) - i)
                eta = f", осталось ~{int(left // 60)} мин" if left >= 60 else f", осталось ~{int(left)} с"
            report(f"{'Доработка' if fix else 'Озвучка'} (вариантов: {base_cand}{'+' if fix else ''}): {i}/{len(lines)}{eta}", i, len(lines))
            candidates: list[list[tuple[np.ndarray, int]]] = [[] for _ in chunk]
            plans_fix, texts, acting_refs = [], [], []
            t_line = time.time()
            try:
                for j, l in enumerate(chunk):
                    plan = plans[l["char"]]
                    src = plan["source"]
                    li = l["info"] or {}
                    fixplan = li.get("fix") if fix else None
                    deliv = {**(li.get("delivery") or {}), **((fixplan or {}).get("delivery") or {})}
                    text = deliv.get("text") or l["ru"]
                    if not director_same(text, l["ru"]):
                        text = l["ru"]
                    plans_fix.append(fixplan)
                    texts.append(text)
                    maxlen = max((l["duration"] or 2) * 2.0, 3.0) + len(l["ru"]) * 0.03
                    ref = refs[l["char"]]
                    params = {"speaker": ref.get("speaker"), **self._style_params(p, l, src)}
                    ref = donors.acting_reference(ref, params, deliv)
                    acting_refs.append(ref)
                    if src == "ru":
                        params["temperature"] = 0.75 + 0.05 * min(3, int(deliv.get("intensity") or 0))
                        params["subtalker_dosample"] = False
                    if fixplan:
                        if fixplan.get("temperature"):
                            params["temperature"] = fixplan["temperature"]
                        if deliv.get("temperature"):
                            params["temperature"] = deliv["temperature"]
                    note_t = _parse_note(notes.get(l["char"])).get("temperature")
                    if note_t:
                        params["temperature"] = note_t
                    n_cand = base_cand + ((fixplan or {}).get("extra", FIX_EXTRA) if fix else 0)
                    rnd = int((fixplan or {}).get("round") or 0) if fix else 0
                    if src in ("ru", "custom") and n_cand > 1:  # все варианты одной пачкой — быстрее по одному; зерно общее
                        seed = line_seed(l["id"], take, 0) + 7919 * rnd
                        relaxed = n_cand // 3 if src == "ru" and (fixplan or {}).get("relax_stress") else 0
                        normal = n_cand - relaxed
                        for count, options, offset in ((normal, params, 0),
                                                        (relaxed, {**params, "relax_stress": True}, normal)):
                            for start in range(0, count, candidate_batch):
                                size = min(candidate_batch, count - start)
                                # При примеси слов из образца часть повторов получает только отпечаток диктора.
                                prompt = {**ref, "text": None} if offset and ref.get("donor") else ref
                                candidates[j] += tts.synthesize(src, [text] * size, [prompt] * size, [maxlen] * size, options,
                                                                seed=seed + offset + start)
                    else:
                        for k in range(n_cand):
                            candidates[j] += tts.synthesize(src, [text], [ref], [maxlen], params,
                                                            seed=line_seed(l["id"], take, k) + 7919 * rnd)
            except Exception as e:
                for l in chunk:
                    p.update_line(l["id"], status=l["status"] if l["gen"] else "error", error=str(e)[:300])
                traceback.print_exc()
                continue
            for l, cands, fixplan, text, ref in zip(chunk, candidates, plans_fix, texts, acting_refs):
                plan = plans[l["char"]]
                voice_key = voice_keys[l["char"]]
                l["_reuse_asr"] = inline_asr
                orig, orig_sr = audio.read(p.dir / l["orig"])
                raw = []  # (wav, sr) до подгонки — по ним меряем голос и акцент (без вклеенного оригинала)
                scored = []  # (fitted, finfo)
                speedup = (fixplan or {}).get("max_speedup") or s["max_speedup"]
                timbre_error = None
                for wav, sr in cands:
                    try:
                        wav, sr = self._apply_voice(p, l, plan, wav, sr, notes.get(l["char"]))
                    except Exception as e:
                        timbre_error = str(e)[:200]
                        print(f"перенос тембра ({l['id']}): {e}")
                        continue
                    fitted, finfo = self._fit_line(p, l, wav, sr, orig, orig_sr, speedup)
                    raw.append((wav, sr))
                    scored.append((fitted, finfo))
                cands.clear()
                if not scored:
                    p.update_line(l["id"], status=l["status"] if l["gen"] else "error",
                                  error=f"Перенос тембра не удался: {timbre_error or 'нет вариантов'}")
                    continue
                previous_info = l["info"] or {}
                best, best_info, best_judge, best_k = None, None, None, 0
                judging = use_judge and (len(scored) > 1 or inline_asr)
                heard_all = asr.transcribe(raw, language="russian") if judging and inline_asr else [None] * len(scored)
                prons = pron.check(raw, [l["ru"]] * len(raw), mixed=False) if judging and use_pron else [None] * len(raw)
                centroid, floor = self._ru_voice(p, l["char"], plan["timbre"], reference=ref) if use_ecapa else (None, None)
                embs = judge.ecapa_embed(raw) if use_ecapa and centroid is not None else None
                cons = [float(e @ centroid) for e in embs] if embs is not None else [None] * len(raw)
                orig_emo, orig_ev = self._orig_judge(p, l) if judging else (None, None)
                ostats = self._orig_profile(p, l, orig, orig_sr) if judging else None
                gen_stats = [audio.pitch_profile(*w) for w in raw] if judging else [None] * len(raw)
                target_pitch = self._target_pitch(p, l) if plan["timbre"] else self.profile_f0(p, l["char"])
                for k, ((fitted, finfo), heard) in enumerate(zip(scored, heard_all)):
                    jr = None
                    if judging:
                        jr = judge.judge_line((fitted, orig_sr), l["ru"], (orig, orig_sr), profiles.get(l["char"]),
                                              heard=heard, orig_emotion=orig_emo, orig_events=orig_ev,
                                              full=self._judge_ready_quiet(), profile_f0=target_pitch,
                                              consistency=cons[k], cons_floor=floor, pron=prons[k],
                                              gen_stats=gen_stats[k], orig_stats=ostats, events_kept=finfo.get("kept"))
                        jr["problems"] = judge._problems(jr)
                    if cons[k] is not None and floor is not None and cons[k] < floor:
                        jr = jr or {"score": 0, "reasons": [], "codes": []}
                        jr.update(verdict="rework", consistency=round(cons[k], 3))
                        if "drift" not in jr.get("codes", []):
                            jr.setdefault("codes", []).append("drift")
                        jr["problems"] = judge._problems(jr)
                    ratio = len(raw[k][0]) / raw[k][1] / max(len(orig) / orig_sr, 0.3)
                    cost = judge.delivery_cost(ostats, gen_stats[k], ratio) if judging else 0
                    finfo["delivery_cost"] = cost
                    score = judge.rank_take(jr, cons[k], floor, prons[k], cost)
                    if best is None or score > best_score:
                        best, best_info, best_judge, best_k, best_score = fitted, finfo, jr or {"score": 0}, k, score
                previous_rank = previous_info.get("candidate_rank")
                if (fix and previous_info.get("voice_key") == voice_key and previous_rank is not None
                        and best_score <= previous_rank and l["gen"] and (p.dir / l["gen"]).is_file()):
                    continue
                if embs is not None and cons[best_k] is not None and best_judge.get("verdict") != "rework":
                    self._ru_voice_note(p, l["char"], cons[best_k], plan["timbre"])
                if i < 12 or i % 200 == 0:
                    print(f"озвучка: реплика {i} ({l['char']}, {len(scored)} вар.) за {time.time() - t_line:.1f} с")
                t_line = time.time()
                out = p.gen_dir / Path(l["orig"]).name
                st = self.state[gid]
                replaced = st.setdefault("_previous_audio", {})
                if l["gen"]:
                    if l["id"] not in st.get("produced", []):
                        replaced[l["id"]] = {k: l[k] for k in ("gen", "gen_duration", "status", "error", "info")}
                    if l["id"] in replaced and Path(replaced[l["id"]]["gen"]) == out.relative_to(p.dir):
                        out = out.with_name(out.stem + "-updated" + out.suffix)
                temp = out.with_suffix(".tmp.wav")
                audio.write(temp, best, orig_sr)
                os.replace(temp, out)
                ratio = best_info.get("ratio", 1.0)
                old_info = l["info"] or {}
                new_info = {"fit": best_info, "flag": "long" if ratio > 1.35 else ("short" if ratio < 0.45 else None),
                            "engine": plan["source"], "timbre": plan["timbre"], "candidates": len(scored),
                            "reference_policy": REFERENCE_POLICY, "voice_key": voice_key, "candidate_rank": best_score,
                            "dry_check": {"heard": heard_all[best_k], "pron": prons[best_k], "f0": gen_stats[best_k],
                                          "target_pitch": target_pitch},
                            "plan": {"tier": plan["tier"], "source": plan["source"], "donor": (plan["donor"] or {}).get("id"),
                                     "style": ref.get("style"), "timbre": plan["timbre"]},
                            "consistency": None if cons[best_k] is None else round(cons[best_k], 3), "consistency_floor": floor,
                            "speech": old_info.get("speech"), "style": self._style_cache.get((p.id, l["id"])),
                            "delivery": old_info.get("delivery"), "performance": old_info.get("performance"), "sub": old_info.get("sub"),
                            "speaker_manual": old_info.get("speaker_manual"), "adaptation": old_info.get("adaptation"),
                            "spoken": text if text != l["ru"] else None}
                if fixplan:
                    new_info["fix"] = fixplan
                    new_info["fix_history"] = (old_info.get("fix_history") or [])[-4:] + [
                        {"round": fixplan.get("round"), "problems": fixplan.get("problems"), "score_before": (old_info.get("judge") or {}).get("score")}]
                if (use_judge or use_ecapa) and best_judge.get("verdict"):
                    new_info["judge"] = best_judge
                    if any(x.get("code") == "emotion" for x in best_judge.get("problems", [])):
                        best_info["requires_review"] = True
                p.update_line(l["id"], gen=str(out.relative_to(p.dir)), gen_duration=round(len(best) / orig_sr, 3),
                              status="generated", info=new_info, error=None)
                st.setdefault("produced", []).append(l["id"])
            power.pause(time.time() - batch_started)
            if ids is None:  # персонаж озвучен целиком — предложить послушать, пока идут остальные
                for c in {l["char"] for l in chunk}:
                    if last_pos.get(c, -1) < i + batch:
                        self._mark_review(p, c)
        report(f"Озвучка: {len(lines)}/{len(lines)}", len(lines), len(lines))
        if use_judge and not fix and not self.cancel_flag.is_set():
            self._do_judge(gid, ids=[l["id"] for l in lines], quick=False, rounds=3 if s["quality"] == "thorough" else 2)
        if ids is None and not fix and s["auto_install"] and not self.cancel_flag.is_set():
            # Без прослушивания устанавливаются только проверенные реплики без замечаний
            with p.db() as c:
                c.execute("""UPDATE lines SET status='approved' WHERE status='generated'
                    AND json_extract(info, '$.judge.verdict') = 'ok'
                    AND COALESCE(json_extract(info, '$.fit.requires_review'), 0) = 0""")
            self.enqueue(gid, "install")
            self._finish(gid, "Озвучка готова — устанавливаем в игру")

    def _orig_stats(self, p: Project, line: dict) -> tuple[float, float]:
        return self._orig_profile(p, line)[:2]

    def _orig_profile(self, p, line, w=None, sr=None):
        caches = getattr(self, "_orig_stats_cache", None)
        if caches is None:
            caches = self._orig_stats_cache = {}
        if p.id not in caches:
            caches[p.id] = p.get("orig_stats") or {}
        cache = caches[p.id]
        if len(cache.get(line["id"], [])) < 3:
            if w is None:
                w, sr = audio.read(p.dir / line["orig"])
            cache[line["id"]] = list(audio.pitch_profile(w, sr))
            if len(cache) % 250 == 0:
                p.set("orig_stats", cache)
        return tuple(cache[line["id"]])

    def _do_judge(self, gid: str, ids: list[str] | None = None, quick: bool = False, autofix: bool = True, rounds: int = 2):
        """Контролёр: распознать русскую речь, проверить текст, голос (сходство с персонажем и с его остальными
        репликами, высоту), акцент, живость подачи, эмоцию и события оригинала. Каждая проблема получает код
        и конкретный план доработки (_fix_plan); проблемные реплики переозвучиваются по плану, до rounds раз.
        Для проблем подачи режиссёр (языковая модель) получает диагноз и пишет новое указание."""
        self._ensure_originals(gid)
        from . import asr, director, judge, pron, tts
        p, report, s = self.project(gid), self._progress(gid), self.settings(gid)
        lines = [l for l in (p.lines(ids=ids) if ids else p.lines(status="generated,approved,rejected")) if l["gen"]]
        use_pron = not quick and pron.ready()
        if not lines:
            return
        tts.unload()
        report("Контролёр: загрузка моделей…")
        profiles = {}
        for c in {l["char"] for l in lines if not ((l["info"] or {}).get("plan") or {}).get("donor")
                  or (l["info"] or {}).get("timbre")}:
            r = self.character_profile(p, c)
            if r:
                profiles[c] = judge.speaker_embed([r["audio"]])
        use_ecapa = judge.ecapa_ready()
        for i in range(0, len(lines), 8):
            if self._checkpoint():
                return
            chunk = [spoken_line(l) for l in lines[i:i + 8]]
            report(f"Контролёр: проверка {i}/{len(lines)}", i, len(lines))
            files = [str(p.dir / l["gen"]) for l in chunk]
            saved = [(l["info"] or {}).get("dry_check") or {} for l in chunk]
            heard = [record.get("heard") for record in saved]
            missing = [k for k, h in enumerate(heard) if h is None]
            if missing:
                for k, h in zip(missing, asr.transcribe([files[k] for k in missing], language="russian")):
                    heard[k] = h
            prons = [record.get("pron") for record in saved]
            missing = [k for k, result in enumerate(prons) if result is None]
            if use_pron and missing:
                for k, result in zip(missing, pron.check([files[k] for k in missing], [chunk[k]["ru"] for k in missing])):
                    prons[k] = result
            missing = [k for k, l in enumerate(chunk) if (l["info"] or {}).get("consistency") is None]
            embs = dict(zip(missing, judge.ecapa_embed([files[k] for k in missing]))) if use_ecapa and missing else {}
            for k, (l, h) in enumerate(zip(chunk, heard)):
                try:
                    orig_emo, orig_ev = self._orig_judge(p, l) if not quick else (None, None)
                    cons, floor = None, None
                    stored = l["info"] or {}
                    if stored.get("reference_policy") in (2, 3, REFERENCE_POLICY) and stored.get("consistency") is not None:
                        cons, floor = stored["consistency"], stored["consistency_floor"]
                    elif k in embs:
                        centroid, floor = self._ru_voice(p, l["char"])
                        cons = float(embs[k] @ centroid) if centroid is not None else None
                    stats = saved[k].get("f0")
                    if stats is None:
                        stats = audio.f0_stats(*audio.read(p.dir / l["gen"]))
                    plan = stored.get("plan") or {}
                    profile = None if plan.get("donor") and not plan.get("timbre") else profiles.get(l["char"])
                    res = judge.judge_line(str(p.dir / l["gen"]), l["ru"], str(p.dir / l["orig"]),
                                           profile, heard=h, orig_emotion=orig_emo, orig_events=orig_ev,
                                           full=not quick, profile_f0=saved[k].get("target_pitch") or self.profile_f0(p, l["char"]),
                                           consistency=cons, cons_floor=floor, pron=prons[k],
                                           gen_stats=stats, orig_stats=self._orig_stats(p, l),
                                           events_kept=((l["info"] or {}).get("fit") or {}).get("kept"))
                    res["problems"] = judge._problems(res)
                except Exception as e:
                    res = {"score": 0, "verdict": "rework", "reasons": [f"проверка не удалась: {e}"], "problems": []}
                info = dict(l["info"] or {})
                info["judge"] = res
                if any(x.get("code") == "emotion" for x in res.get("problems", [])):
                    info["fit"] = {**(info.get("fit") or {}), "requires_review": True}
                p.update_line(l["id"], info=info)
        stats_cache = getattr(self, "_orig_stats_cache", {}).get(p.id)
        if stats_cache:
            p.set("orig_stats", stats_cache)
        asr.unload()
        judge.unload()
        pron.unload()
        checked = p.lines(ids=[l["id"] for l in lines])
        rework = [l for l in checked if (l["info"].get("judge") or {}).get("verdict") == "rework" and l["status"] == "generated"]
        if rework and autofix and s["autofix"] and rounds > 0 and not self.cancel_flag.is_set():
            # план доработки на каждую реплику; проблемы подачи — режиссёру с диагнозом
            need_dir = []
            for l in rework:
                plan = self._fix_plan(l)
                info = dict(l["info"] or {})
                info["fix"] = plan
                l["info"] = info
                p.update_line(l["id"], info=info)
                if plan.get("director"):
                        need_dir.append(l)
            if need_dir and self._director_ready(gid):
                report(f"Режиссёр: новая подача для {len(need_dir)} реплик…")
                tr = self._translator_for(gid)
                for l in need_dir:
                    if self._checkpoint():
                        break
                    j = l["info"].get("judge") or {}
                    diag = "\n".join([l["info"]["fix"]["plan"], *(j.get("reasons") or []),
                                       f"В оригинале: {director.describe_orig(l['info'].get('style'))}"])
                    d = director.fix(tr, spoken_line(l), diag, (l["info"] or {}).get("delivery"))
                    if d:
                        info = dict(l["info"])
                        info["fix"] = {**info["fix"], "delivery": d, "plan": info["fix"]["plan"] + f"; режиссёр: «{d['note']}»"}
                        p.update_line(l["id"], info=info)
                self._release_translator()
            report(f"Контролёр: доработка {len(rework)} реплик по плану…")
            self._do_generate(gid, ids=[l["id"] for l in rework], fix=True)
            if self._checkpoint():
                return
            self._do_judge(gid, ids=[l["id"] for l in rework], quick=quick, autofix=True, rounds=rounds - 1)
            still = sum(1 for l in p.lines(ids=[l["id"] for l in rework]) if (l["info"].get("judge") or {}).get("verdict") == "rework")
            self._finish(gid, f"Контролёр: проверено {len(lines)}, доработано {len(rework)}, "
                              f"осталось проверить на слух {still}")
            return
        self._finish(gid, f"Контролёр: проверено {len(lines)}, требуют доработки {len(rework)}")



    def _style_params(self, p: Project, line: dict, engine: str) -> dict:
        """Подача под оригинал: эмоция (классификатор), громкость относительно обычной речи персонажа,
        темп, паузы и динамика (по огибающей оригинала). CustomVoice получает инструкцию словами,
запасной CustomVoice — инструкцию словами."""
        cached = self._style_cache.get((p.id, line["id"])) or (line.get("info") or {}).get("style")
        if cached and engine == "ru" and "emotion_conf" in cached:
            if len(self._style_cache) >= 2000:
                self._style_cache.pop(next(iter(self._style_cache)))
            self._style_cache[(p.id, line["id"])] = cached
            return {"emotion": cached["emotion"], "emotion_conf": cached["emotion_conf"]}
        emo, conf = "neutral", 0.0
        if self._judge_ready_quiet():
            try:
                from . import judge
                emo, conf = judge.emotion(str(p.dir / line["orig"]))
            except Exception:
                pass
        if conf < 0.4:
            emo = "neutral"
        loud = self._loudness_delta(p, line)  # дБ относительно обычной громкости персонажа
        w, sr = audio.read(p.dir / line["orig"])
        feat = audio.speech_features(w, sr)
        base = self._speech_baseline(p, line["char"])  # обычные темп/паузы/динамика этого персонажа
        fast = feat["dur"] > 1 and feat["rate"] > base["rate"] * 1.5
        slow = feat["dur"] > 1.5 and feat["rate"] < base["rate"] * 0.7
        pauses = feat["dur"] > 2.5 and feat["pause_ratio"] > base["pause_ratio"] + 0.22
        expressive = feat["dyn_db"] > base["dyn_db"] + 3
        flat = feat["dur"] > 2 and feat["dyn_db"] < base["dyn_db"] - 3
        style = {"emotion": emo, "emotion_conf": round(conf, 2), "loud": round(loud, 1), **feat,
                 "tags": [t for t, on in (("fast", fast), ("slow", slow), ("pauses", pauses),
                                          ("expressive", expressive), ("flat", flat)) if on]}
        self._style_cache[(p.id, line["id"])] = style
        if len(self._style_cache) > 2000:
            self._style_cache.pop(next(iter(self._style_cache)))
        note = _parse_note((p.get("char_notes") or {}).get(line["char"]))
        if engine == "voxcpm":
            from .performance import instruction
            plan = self._source_performance(p, line)
            return {"emotion": emo, "instruct": instruction(style, (line.get("info") or {}).get("delivery"),
                                                           plan.get("vocal_style")),
                    "temperature": 0.8}
        if engine == "ru":
            temp = 0.9 if emo not in ("neutral", "calm") else 0.8
            return {"emotion": emo, "emotion_conf": conf, "temperature": note.get("temperature", temp)}
        if engine != "custom":
            return {"emotion": emo, "rate": "fast" if fast else "slow" if slow else None}
        parts = [EMOTION_INSTRUCT.get(emo, "")]
        if not fast:  # модель склонна тараторить по-русски — просим спокойный темп, если оригинал не спешит
            parts.append("Natural, unhurried pace, clear articulation.")
        if loud >= 6:
            parts.append("Loud, almost shouting.")
        elif loud <= -8:
            parts.append("Very quietly, almost whispering.")
        if fast:
            parts.append("Speak fast, in a hurry.")
        elif slow:
            parts.append("Speak slowly and deliberately.")
        if pauses:
            parts.append("With noticeable pauses, as if hesitating.")
        if expressive:
            parts.append("Very expressive, with strong rises and falls.")
        elif flat:
            parts.append("Even, flat intonation.")
        if note.get("text"):
            parts.append(note["text"])  # комментарий пользователя — прямо в инструкцию модели
        ins = " ".join(x for x in parts if x).strip()
        return {"instruct": ins, "emotion": emo, "temperature": note.get("temperature", 0.85 if emo not in ("neutral", "calm") else 0.75)}

    def _speech_baseline(self, p: Project, char: str) -> dict:
        """Медианные темп, доля пауз и динамика по репликам персонажа (до 120 штук): подача каждой реплики
        описывается относительно его обычной манеры, а не абсолютными порогами."""
        cache = getattr(self, "_base_cache", None)
        if cache is None:
            cache = self._base_cache = {}
        key = (p.id, char)
        if key not in cache:
            lines = [l for l in p.lines(char=char) if 1.0 <= (l["duration"] or 0) <= 10][:120]
            feats = []
            for l in lines:
                try:
                    w, sr = audio.read(p.dir / l["orig"])
                    feats.append(audio.speech_features(w, sr))
                except Exception:
                    pass
            if len(feats) >= 5:
                cache[key] = {k: float(np.median([f[k] for f in feats])) for k in ("rate", "pause_ratio", "dyn_db")}
            else:
                cache[key] = {"rate": 4.0, "pause_ratio": 0.3, "dyn_db": 13.0}
        return cache[key]

    def profile_f0(self, p: Project, char: str) -> float:
        """Обычная высота голоса персонажа по его профилю (Гц), кэш в проекте: по ней подбирается диктор,
        проверяется высота каждой русской реплики и дообученной модели (чтобы старик не стал ребёнком)."""
        cache = p.get("voice_f0") or {}
        if char in cache:
            return float(cache[char])
        prof = self.character_profile(p, char)
        f0 = 0.0
        if prof:
            try:
                w, sr = audio.read(prof["audio"])
                f0 = audio.f0_median(w, sr)
            except Exception:
                f0 = 0.0
        cache[char] = round(f0, 1)
        p.set("voice_f0", cache)
        return f0

    def _mark_review(self, p: Project, char: str):
        """Персонаж озвучен — показать в студии «послушать и одобрить» (пока озвучиваются остальные)."""
        review = p.get("review") or {}
        n = p.count(char=char, status="generated")
        if n:
            review[char] = {"at": time.time(), "lines": n, "state": "ready"}
            p.set("review", review)

    def review_approve(self, p: Project, char: str) -> int:
        with p.db() as c:
            n = c.execute("UPDATE lines SET status='approved' WHERE status='generated' AND char=?", (char,)).rowcount
        review = p.get("review") or {}
        review[char] = {**review.get(char, {}), "state": "approved", "at": time.time()}
        p.set("review", review)
        return n

    def review_reset(self, p: Project, char: str) -> list[str]:
        """Сбросить озвучку персонажа (кроме реплик, одобренных вручную раньше) — для переозвучки с учётом комментария."""
        ids = [l["id"] for l in p.lines(char=char) if l["status"] in ("generated", "approved", "rejected")]
        with p.db() as c:
            c.execute("UPDATE lines SET gen=NULL, gen_duration=NULL, info=NULL, status='translated' "
                      "WHERE char=? AND status IN ('generated','approved','rejected')", (char,))
        review = p.get("review") or {}
        review.pop(char, None)
        p.set("review", review)
        return ids

    @staticmethod
    def _apply_note(wav: np.ndarray, sr: int, note: str | None) -> tuple[np.ndarray, int]:
        """Темп и высота по комментарию к персонажу («медленнее», «ниже»…) — после синтеза."""
        prm = _parse_note(note)
        if prm.get("speed") and abs(prm["speed"] - 1) > 0.02:
            wav = audio.time_stretch(wav, sr, prm["speed"])
        if prm.get("pitch"):
            try:
                import librosa
                wav = librosa.effects.pitch_shift(wav.astype(np.float32), sr=sr, n_steps=float(prm["pitch"]))
            except Exception as e:
                print(f"сдвиг высоты по комментарию не удался: {e}")
        return wav, sr

    def _source_performance(self, p: Project, line: dict) -> dict:
        from . import asr, judge, performance
        path = p.dir / line["orig"]
        info = dict(line.get("info") or {})
        cached = info.get("performance") or {}
        effects = (line.get("src") or {}).get("effects",
            {**DEFAULT_SETTINGS, **(p.get("settings") or {})}.get("effects_mode", "unknown"))
        if (cached.get("source") == performance.fingerprint(path) and cached.get("effects") == effects
                and not any(x.startswith("Анализ оригинала:") for x in cached.get("warnings", []))):
            return cached
        try:
            words = asr.words(str(path), language="english")
            plan = performance.analyse(path, words, classify=judge.classify_segment, effects=effects)
        except Exception as error:
            plan = performance.analyse(path, [], effects=effects)
            plan["warnings"].append(f"Анализ оригинала: {error}")
        finally:
            if not line.get("_reuse_asr"):
                asr.unload()
        info["performance"] = plan
        line["info"] = info
        p.update_line(line["id"], info=info)
        return plan

    def _edges(self, p: Project, line: dict) -> dict:
        """Границы смеха/вздохов по краям оригинала (кэш в проекте): эти куски остаются из оригинала."""
        from . import judge, models
        cache = p.get("edges") or {}
        if line["id"] in cache and (cache[line["id"]] or {}).get("v") == judge.EDGES_VERSION:
            return cache[line["id"]]
        res = {"lead": 0.0, "trail": None, "dur": None, "events": []}
        if models.path("judge-events"):
            try:
                res = judge.event_edges(str(p.dir / line["orig"]))
            except Exception as e:
                print(f"края реплики: {e}")
        cache[line["id"]] = res
        if len(cache) % 50 == 0 or res["events"]:
            p.set("edges", cache)
        return res

    def _fit_line(self, p: Project, line: dict, wav: np.ndarray, sr: int, orig: np.ndarray, orig_sr: int,
                  max_speedup: float) -> tuple[np.ndarray, dict]:
        """Подогнать русскую речь под оригинал: эхо и фон оригинала (acoustics), смех/вздох/кашель по краям
        и внутри оригинала сохраняются и вклеиваются (_fit_core)."""
        from . import acoustics
        settings = {**DEFAULT_SETTINGS, **(p.get("settings") or {})}
        src = line.get("src") or {}
        mode = src.get("effects", settings.get("effects_mode", "auto"))
        room = None
        if acoustics.wants_room(mode) and not (src.get("effect_stems") or {}).get("impulse"):
            try:
                if "_room" not in line:
                    line["_room"] = acoustics.analyse_room(orig, orig_sr, mode)
                room = line["_room"]
                if room:
                    wav = acoustics.apply_room(wav, sr, room, seed=zlib.crc32(line["id"].encode()) & 0xFFFF)
            except Exception as e:
                print(f"акустика ({line['id']}): {e}")
                room = None
        fitted, info = self._fit_core(p, line, wav, sr, orig, orig_sr, max_speedup)
        if room:
            info = {**info, "room": room}
            if acoustics.useful_noise(room.get("noise_db")):
                fitted = acoustics.noise_bed(fitted, orig_sr, room["noise_db"], seed=zlib.crc32(line["id"].encode()) & 0xFFFF)
        return fitted, info

    def _fit_core(self, p: Project, line: dict, wav: np.ndarray, sr: int, orig: np.ndarray, orig_sr: int,
                  max_speedup: float) -> tuple[np.ndarray, dict]:
        """Подогнать русскую речь под оригинал; смех/вздох/кашель по краям оригинала сохраняются и приклеиваются."""
        if {**DEFAULT_SETTINGS, **(p.get("settings") or {})}.get("preserve_performance", True):
            from . import performance
            plan = self._source_performance(p, line)
            fitted, info = performance.compose(wav, sr, orig, orig_sr, plan, max_speedup)
            # Optional speech-free stems/IR are project assets, never arbitrary external paths.
            effects = (line.get("src") or {}).get("effect_stems") or {}
            stems = {}
            for key in ("background", "impulse"):
                if effects.get(key):
                    source = (p.dir / effects[key]).resolve()
                    if not source.is_relative_to(p.dir.resolve()):
                        raise ValueError("Дорожка эффекта вне проекта")
                    data, rate = audio.read(source)
                    stems[key] = audio.resample(data, rate, orig_sr)
            if stems:
                fitted = performance.mix_stems(fitted, orig_sr, **stems, wet=effects.get("wet", .2))
            return fitted, info
        e = self._edges(p, line)
        lead, trail = float(e.get("lead") or 0.0), e.get("trail")
        dur = len(orig) / orig_sr
        if trail is None or trail > dur:
            trail = dur
        if not e.get("events") or trail - lead < 0.3:
            fitted, info = audio.fit_to_original(wav, sr, orig, orig_sr, max_speedup=max_speedup)
            return fitted, info
        # Паузы между смехом/вздохом и речью — как у актёра: ищем в оригинале, где речь реально начинается
        # (и где заканчивается перед концовкой), и оставляем эти куски оригинала; запасное значение — настройка
        default_gap = float({**DEFAULT_SETTINGS, **(p.get("settings") or {})}.get("event_gap", 0.3))
        lead_cut, trail_cut = lead, trail
        if lead > 0:
            onset = audio.speech_onset(orig, orig_sr, lead, min(trail, lead + 1.2))
            gap = (onset - lead) if onset is not None else default_gap
            lead_cut = lead + max(0.12, min(0.6, gap))
        if trail < dur:
            offset = audio.speech_offset(orig, orig_sr, max(lead_cut, trail - 1.2), trail)
            gap2 = (trail - offset) if offset is not None else 0.15
            trail_cut = trail - max(0.05, min(0.6, gap2))
        if trail_cut - lead_cut < 0.4:  # речи должно остаться хоть что-то
            lead_cut, trail_cut = lead, trail
        speech = orig[int(lead_cut * orig_sr): int(trail_cut * orig_sr)]
        fitted, info = audio.fit_to_original(wav, sr, speech, orig_sr, max_speedup=max_speedup)
        out = audio.splice_edges(orig, orig_sr, fitted, lead_cut, trail_cut)
        info = {**info, "kept": e["events"], "lead": lead, "trail": round(dur - trail, 2),
                "gap": round(lead_cut - lead, 2), "gap2": round(trail - trail_cut, 2)}
        return out, info

    def _loudness_delta(self, p: Project, line: dict) -> float:
        cache = getattr(self, "_rms_cache", None)
        if cache is None:
            cache = self._rms_cache = {}
        key = (p.id, line["char"])
        if key not in cache:
            prof = self.character_profile(p, line["char"])
            if prof:
                w, sr = audio.read(prof["audio"])
                cache[key] = audio.rms_db(w)
            else:
                cache[key] = None
        base = cache[key]
        if base is None:
            return 0.0
        w, sr = audio.read(p.dir / line["orig"])
        return audio.rms_db(w) - base

    def _orig_judge(self, p: Project, line: dict):
        """Эмоция и события оригинала — один раз на реплику (кэш в проекте), для выбора варианта и контролёра."""
        from . import judge, models
        cache = getattr(self, "_orig_cache", None)
        if cache is None:
            cache = self._orig_cache = {}
        key = (p.id, line["id"])
        if key not in cache:
            emo = None
            if self._judge_ready_quiet():
                st = self._style_cache.get((p.id, line["id"]))
                if st and st.get("emotion_conf") is not None:
                    emo = (st["emotion"], st["emotion_conf"])
                else:
                    try:
                        emo = judge.emotion(str(p.dir / line["orig"]))
                    except Exception:
                        emo = None
            ev = None
            if models.path("judge-events"):
                try:
                    ev = judge.events(str(p.dir / line["orig"]))
                except Exception:
                    ev = None
            cache[key] = (emo, ev)
            if len(cache) > 20000:
                cache.pop(next(iter(cache)))
        return cache[key]

    def _judge_ready_quiet(self) -> bool:
        from . import judge, models
        return judge.VE_WEIGHTS.exists() and models.path("judge-emotion8") is not None

    def _render(self, gid: str, p: Project, char: str, lines: list[dict], out_dir: Path, seed: int | None = None,
                plan: dict | None = None, timbre: bool = True, take: int = 0, dry: bool = False,
                raw_takes=None, on_progress=None) -> tuple[list[str], float | None]:
        """Озвучить реплики персонажа в out_dir по его плану (timbre=False — тот же план без переноса тембра);
        зёрна — как у полной озвучки для прогона take (line_seed), если seed не задан явно.
        Вернуть файлы и среднюю похожесть на персонажа."""
        from . import judge, pron, tts
        plan = dict(plan or self.voice_plan(p, char))
        if not timbre:
            plan.update(timbre=False, rvc=None)
        prof_long = self.character_profile(p, char)
        profile_emb = judge.speaker_embed([prof_long["audio"]]) if prof_long and judge.VE_WEIGHTS.exists() else None
        src = plan["source"]
        outs = []
        ref = self.line_ref(p, lines[0], plan) if lines else None
        note = (p.get("char_notes") or {}).get(char)
        # Оценка по исходной интонации, тембру и произношению до примесей из оригинала.
        # Иначе проба — один случайный вариант и звучит иначе, чем потом в игре.
        n_cand = CANDIDATES.get(self.settings(gid)["quality"], 3) if src in ("ru", "custom") else 1
        centre, floor = self._ru_voice(p, char, plan["timbre"], ref) if n_cand > 1 and judge.ecapa_ready() else (None, None)
        check_words = n_cand > 1 and self._judge_ready(gid) and pron.ready()
        batch_size = min(n_cand, 3) if check_words else n_cand
        picked = []
        for index, l in enumerate(lines):
            def progress(part, message):
                if on_progress:
                    on_progress(index, part, message)
                    if self._checkpoint():
                        raise InterruptedError("Проверка остановлена")

            progress(0, "анализ подачи")
            params = {"speaker": ref.get("speaker"), **self._style_params(p, l, src)}
            deliv = (l["info"] or {}).get("delivery") or {}
            text = deliv.get("text") if deliv.get("text") and director_same(deliv["text"], l["ru"]) else l["ru"]
            if src == "ru":
                params["temperature"] = 0.75 + 0.05 * min(3, int(deliv.get("intensity") or 0))
                params["subtalker_dosample"] = False
            acting = donors.acting_reference(ref, params, deliv)
            count = n_cand if centre is not None or check_words else 1
            # Калибровка сравнивает одни и те же исходные дубли до и после RVC.
            # Кэш живёт только в пределах одного сравнения, без файлов и тензоров GPU.
            key = (index, l["id"])
            cands = raw_takes.pop(key, []) if raw_takes is not None and timbre else []
            start_seed = line_seed(l["id"], take, 0) if seed is None else seed
            maxlen = max((l["duration"] or 2) * 2, 3) + len(l["ru"]) * 0.03
            for start in range(len(cands), count, batch_size):
                size = min(batch_size, count - start)
                progress(0.6 * start / count, f"синтез, готово дублей {start} из {count}")
                cands.extend(tts.synthesize(src, [text] * size, [acting] * size, [maxlen] * size, params,
                                            seed=start_seed + start))
            if raw_takes is not None and not timbre:
                raw_takes[key] = cands
            voiced = []
            for k, (w, r) in enumerate(cands):
                if plan["timbre"]:
                    start = 0 if raw_takes is not None else 0.6
                    progress(start + (0.9 - start) * k / len(cands), f"перенос тембра, дубль {k + 1} из {len(cands)}")
                voiced.append(self._apply_voice(p, l, plan, w, r, note))
            progress(0.9, "сравнение дублей")
            best = 0
            if len(voiced) > 1:
                similarities = judge.ecapa_embed(voiced) @ centre if centre is not None else [None] * count
                checks = pron.check(voiced, [l["ru"]] * count, mixed=False) if check_words else [None] * count
                original = self._orig_profile(p, l)
                costs = [judge.delivery_cost(original, audio.pitch_profile(w, sr),
                                             len(w) / sr / max(l.get("duration") or 0.3, 0.3)) for w, sr in voiced]
                def sample_score(k):
                    bad = checks[k] and checks[k].get("words") and checks[k]["cer"] > pron.ACCENT_CER
                    return judge.rank_take({"codes": ["accent"] if bad else []}, similarities[k], floor, checks[k], costs[k])
                best = max(range(len(voiced)), key=sample_score)
            picked.append(best)
            outs.append(voiced[best])
        self._last_render_picked = picked
        files, sims = [], []
        for l, (wav, sr) in zip(lines, outs):
            if not dry:
                orig, osr = audio.read(p.dir / l["orig"])
                wav, _ = self._fit_line(p, l, wav, sr, orig, osr, self.settings(gid)["max_speedup"])
                sr = osr
            f = out_dir / Path(l["orig"]).name
            audio.write(f, wav, sr)
            files.append(str(f.relative_to(p.dir)))
            if profile_emb is not None:
                sims.append(judge.voice_similarity(str(f), profile_emb))
        return files, (round(float(np.mean(sims)), 3) if sims else None)

    # --- подготовка ---

    def _do_prepare(self, gid: str, generate_after: bool = False, retrain: bool = False):
        """Автоматическая подготовка: реплики → русский текст → отсев неречевых → кто говорит → обучение тембра
        главных персонажей → пробы."""
        from . import accel, asr, engines, timbre, tts
        accel.require_gpu()
        self._ensure_originals(gid)
        p, report = self.project(gid), self._progress(gid)
        if not p.get("extracted_at") or not p.stats()["total"]:
            self._do_extract(gid)
        for step in (self._do_subtitles, self._do_transcribe, self._do_translate, self._do_screen, self._auto_speakers):
            if self._checkpoint():
                return
            step(gid)
        if self._checkpoint():
            return
        if p.get("adapter") == "reengine" and not p.count(status="generated,approved,rejected"):
            from . import speakers
            moved, scenes = speakers.align_reengine(p)
            report(f"Голоса RE Engine: уточнено реплик {moved}, цельных сцен оставлено в оригинале {scenes}")
        s = self.settings(gid)
        if timbre.level(s):
            if not engines.rvc_available():
                from .engines import install as engine_install
                try:  # среда тембра ставится сама: выбора движков в студии нет
                    engine_install.install("rvc", lambda m: report(f"Перенос тембра: {m}"))
                except Exception as e:
                    print(f"среда тембра не установилась: {e}")
            if not engines.rvc_available():
                report("Перенос тембра не установлен — главные персонажи пойдут быстрым путём")
            else:
                plan = timbre.plan(self, gid)
                todo = [c for c in plan["planned"] if c["retrain"] or retrain]
                sample_ids = {c["id"] for c in self._sample_chars(p)}
                if todo:
                    self._release_translator()
                    asr.unload()
                    tts.unload()
                for i, c in enumerate(todo, 1):
                    if self._checkpoint():
                        return
                    report(f"Обучение тембра: {c['name']} ({i}/{len(todo)}), ~{c['est_minutes']} мин…")
                    try:
                        timbre.train(self, gid, c["id"])
                        if c["id"] in sample_ids:  # проба сразу после обучения — слушать, не дожидаясь остальных
                            self._do_samples(gid, only_char=c["id"])
                    except Exception as e:
                        if self._checkpoint():
                            return
                        print(f"обучение тембра {c['name']} не удалось: {e}")
                        traceback.print_exc()
        if self._checkpoint():
            return
        self._do_samples(gid)
        p.set("prepared_at", time.time())
        if self.settings(gid)["auto_install"]:  # режим «на ночь»: дальше без участия пользователя
            self.enqueue(gid, "generate")
            self._finish(gid, "Подготовка завершена — озвучиваем всю игру и ставим без прослушивания")
            return
        if generate_after:
            self.enqueue(gid, "generate")
            self._finish(gid, "Подготовка завершена. Озвучка в очереди")
            return
        self._finish(gid, "Подготовка завершена — послушайте, как звучат персонажи")

    def _sample_chars(self, p: Project) -> list[dict]:
        sel = self.selected(p)
        speech = {}
        for line in p.lines():
            if (line["char"] in sel and line["ru"] and line["status"] != "skipped"
                    and 1.2 <= (line["duration"] or 0) <= 12):
                speech.setdefault(line["char"], []).append(line)
        chars = [c for c in p.characters() if len(speech.get(c["id"], [])) >= SAMPLE_LINES]
        chars.sort(key=lambda c: -sum(l["duration"] or 0 for l in speech[c["id"]]))
        return chars[:SAMPLE_CHARS]

    def _do_samples(self, gid: str, next_variant: bool = False, only_char: str | None = None):
        """Пробы: по 3 реплики главных персонажей по их планам голоса. next_variant — другой прогон (другие
        зёрна). only_char — обновить пробу одного персонажа (сразу после обучения тембра), остальные оставить."""
        self._ensure_originals(gid)
        from . import asr
        p, report = self.project(gid), self._progress(gid)
        if next_variant:
            p.set("voice_variant", self._take(gid) + 1)
        take = self._take(gid)
        chars = self._sample_chars(p)
        if only_char:
            chars = [c for c in chars if c["id"] == only_char] or [c for c in p.characters() if c["id"] == only_char]
        self._release_translator()
        asr.unload()
        sample_groups = {c["id"]: [spoken_line(l) for l in self._sample_lines(p, c["id"])] for c in chars}
        if self._director_ready(gid):
            self._do_direct(gid, [l for group in sample_groups.values() for l in group])
        prev = p.get("samples") if only_char else None
        variant = self.variant_info(gid)
        result = {"engine": variant.get("source"), "variant": variant, "at": time.time(), "partial": bool(only_char),
                  "chars": [c for c in (prev or {}).get("chars", []) if c["id"] != only_char] if prev else []}
        for i, c in enumerate(chars, 1):
            if self._checkpoint():
                return
            report(f"Пробы голосов: {c['name']} ({i}/{len(chars)})", i - 1, len(chars))
            lines = sample_groups[c["id"]]
            if not lines:
                continue
            try:
                plan = self._checked_voice_plan(gid, p, c["id"])
                if self._checkpoint():
                    return
                def sample_progress(index, part, detail):
                    report(f"Пробы · {c['name']} ({i}/{len(chars)}) · реплика {index + 1}/{len(lines)} · {detail}",
                           round(100 * (i - 1 + (index + part) / len(lines))), 100 * len(chars))

                files, sim = self._render(gid, p, c["id"], lines, p.dir / "samples" / _safe(c["id"]),
                                          plan=plan, take=take, on_progress=sample_progress)
            except InterruptedError:
                if self.cancel_flag.is_set():
                    return
                raise
            except Exception as e:
                result["chars"].append({"id": c["id"], "name": c["name"], "error": str(e)[:200], "items": []})
                continue
            result["chars"].append({"id": c["id"], "name": c["name"], "similarity": sim, "trained": plan["timbre"],
                                    "source": plan["source"], "reason": plan["reason"], "reference_policy": REFERENCE_POLICY,
                                    "picked": list(getattr(self, "_last_render_picked", [])),
                                    "items": [{"id": l["id"], "ru": l["ru"], "en": l["en"], "file": f}
                                              for l, f in zip(lines, files)]})
        if only_char:  # сохранить порядок главных персонажей
            order = {c["id"]: i for i, c in enumerate(sorted(p.characters(), key=lambda c: -(c["lines"] or 0)))}
            result["chars"].sort(key=lambda c: order.get(c["id"], 999))
        p.set("samples", result)
        if not only_char:
            self._finish(gid, "Пробы готовы — послушайте")

    @staticmethod
    def _sample_lines(p: Project, char: str) -> list[dict]:
        available = [l for l in p.lines(char=char) if l["ru"] and l["status"] != "skipped"
                     and 0 < (l["duration"] or 0) <= 12]
        preferred = [l for l in available if 2.0 <= l["duration"] <= 8]
        distinct = {}
        for line in preferred:
            distinct.setdefault(line["ru"].casefold().strip(), line)
        for line in available if len(distinct) < SAMPLE_LINES else []:
            distinct.setdefault(line["ru"].casefold().strip(), line)
        candidates = list(distinct.values())
        return candidates[::max(1, len(candidates) // SAMPLE_LINES)][:SAMPLE_LINES]

    def _checked_voice_plan(self, gid: str, p: Project, char: str) -> dict:
        from . import donors, timbre
        plan = self.voice_plan(p, char)
        if plan["source"] != "ru" or not plan["donor"]:
            return plan
        current = (p.get("donors") or {}).get(char, {})
        if not current.get("audition") and not current.get("manual"):
            lines = self._sample_lines(p, char)
            donors.audition(self, p, char, lines)
        updated = self.voice_plan(p, char)
        voice = timbre.entry(p, char)
        validation = (voice or {}).get("val") or {}
        if (updated["tier"] == "main" and voice and voice.get("pth") and (p.dir / voice["pth"]).is_file()
                and voice.get("holdout") and (not validation.get("dry") or validation.get("donor") != updated["donor"]["id"])
                and not self.cancel_flag.is_set()):
            holdout = [l for l in p.lines(ids=voice["holdout"]) if l["ru"]]
            timbre.calibrate(self, gid, char, holdout)
            updated = self.voice_plan(p, char)
        return updated

    def _do_train_voice(self, gid: str, char: str, **_):
        """Обучить модель тембра персонажа (RVC) на его записях — timbre.train; контроль — после озвучки проб."""
        from . import asr, timbre, tts
        if not rvc_available():
            raise RuntimeError("Перенос тембра не установлен — «Система и нейросети» → «Среды движков»")
        self._release_translator()
        asr.unload()
        tts.unload()
        row = timbre.train(self, gid, char)
        name = next((c["name"] for c in self.project(gid).characters() if c["id"] == char), char)
        self._finish(gid, f"Тембр «{name}» обучен за {row['train_seconds'] // 60} мин — {row['reason']}")

    def _do_events_pass(self, gid: str):
        """Для уже озвученных реплик: найти смех/вздохи/кашель по краям оригинала и переозвучить такие реплики
        (чтобы они вошли в русскую реплику из оригинала)."""
        p, report = self.project(gid), self._progress(gid)
        lines = [l for l in p.lines(status="generated,approved") if l["gen"] and not ((l["info"] or {}).get("fit") or {}).get("kept")]
        todo = []
        for i, l in enumerate(lines):
            if self._checkpoint():
                return
            if i % 50 == 0:
                report(f"Поиск смеха и вздохов в оригинале: {i}/{len(lines)}", i, len(lines))
            e = self._edges(p, l)
            if e.get("events"):
                todo.append(l["id"])
        p.set("edges", p.get("edges") or {})
        if not todo:
            self._finish(gid, "Смеха и вздохов по краям реплик не найдено")
            return
        with p.db() as c:
            c.executemany("UPDATE lines SET status='translated' WHERE id=?", [(i,) for i in todo])
        report(f"Переозвучка {len(todo)} реплик со смехом/вздохами из оригинала…")
        self._do_generate(gid, ids=todo)
        if self.settings(gid)["auto_install"]:  # без прослушивания — сразу в одобренные
            with p.db() as c:
                c.executemany("""UPDATE lines SET status='approved' WHERE id=? AND status='generated'
                    AND json_extract(info, '$.judge.verdict') = 'ok'
                    AND COALESCE(json_extract(info, '$.fit.requires_review'), 0) = 0""", [(i,) for i in todo])
        self._finish(gid, f"Вклеены смех/вздохи из оригинала: {len(todo)} реплик")

    # --- контрольная сцена ---

    @staticmethod
    def _safe_name(s: str) -> str:
        return _safe(s)

    def _do_preview(self, gid: str, count: int = 2, engine: str | None = None,
                    ids: list[str] | None = None, label: str | None = None):
        from . import preview
        result = preview.run(self, gid, count, engine, ids, label)
        self._finish(gid, f"Пробы готовы: {result['label']} ({len(result['rows'])})")

    def _do_enginebench(self, gid: str, variants: list[str], label: str | None = None):
        """Стенд движков: закреплённый набор реплик разными вариантами конвейера (enginebench.py)."""
        self._ensure_originals(gid)
        from . import asr, enginebench
        self._release_translator()
        asr.unload()
        res = enginebench.run(self, gid, variants, label)
        best = min((v for v in res["summary"] if res["summary"][v].get("pron_cer") is not None),
                   key=lambda v: res["summary"][v]["pron_cer"], default=None)
        self._finish(gid, f"Стенд готов: {res['label']}, вариантов {len(variants)}"
                          + (f", чище всех произношение у «{best}»" if best else ""))

    # --- установка ---

    def _do_install(self, gid: str):
        p = self.project(gid)
        if not p.count(status="approved"):
            raise RuntimeError("Нет одобренных реплик — сначала прослушайте и одобрите их")
        voice_keys = {}
        for line in p.lines(status="approved"):
            char = line["char"]
            key = (line["info"] or {}).get("voice_key")
            if char in voice_keys and voice_keys[char] != key:
                raise RuntimeError(f"У персонажа «{char}» одобрены разные версии голоса. Переозвучьте его целиком.")
            voice_keys[char] = key
        n = self._adapter(gid).install(p, self._game(gid), self._progress(gid))
        p.set("installed_at", time.time())
        p.set("installed_count", n)
        from . import cleanup
        cleanup.project_garbage(p.dir, dry=False)
        note = ""
        if self.settings(gid).get("after_install", "minimum") == "minimum":
            freed = cleanup.purge_originals(p.dir)
            if freed:
                p.set("originals_purged", {"at": time.time(), "bytes": freed})
                note = f"; освобождено {freed / 2**30:.1f} ГБ (оригиналы, пробы и стенд — их можно вернуть)"
        self._finish(gid, f"Установлено реплик: {n}{note}")

    # --- оригиналы после уборки «минимум» ---

    def _ensure_originals(self, gid: str):
        """Задачам озвучки и контроля нужны оригиналы: если их удалила уборка после установки — вернуть."""
        if self.project(gid).get("originals_purged"):
            self._do_restore_originals(gid)

    def _do_restore_originals(self, gid: str):
        """Вернуть оригиналы, удалённые после установки: извлечь игру заново во временный проект и забрать
        оттуда звук реплик этого проекта. Переводы, статусы и озвучка не трогаются."""
        import shutil
        p, report = self.project(gid), self._progress(gid)
        tmp = Project(f"{gid}~restore")
        try:
            report("Возврат оригиналов: извлечение из игры…")
            self._adapter(gid).extract(tmp, self._game(gid), report)
            have = {l["id"]: l["orig"] for l in tmp.lines()}
            lines = p.lines()
            copied = 0
            for i, l in enumerate(lines, 1):
                src = have.get(l["id"])
                if not src or not (tmp.dir / src).exists():
                    continue
                dst = p.dir / l["orig"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(tmp.dir / src, dst)
                copied += 1
                if i % 200 == 0:
                    report(f"Возврат оригиналов: {i}/{len(lines)}", i, len(lines))
            if not (p.dir / "orig_chunks").exists() and (tmp.dir / "orig_chunks").exists():
                shutil.copytree(tmp.dir / "orig_chunks", p.dir / "orig_chunks")
        finally:
            tmp.close()
            shutil.rmtree(tmp.dir, ignore_errors=True)
        missing = sum(1 for l in p.lines() if not (p.dir / l["orig"]).exists())
        p.set("originals_purged", None)
        self._finish(gid, f"Оригиналы возвращены: {copied} реплик" + (f", не найдено {missing}" if missing else ""))

    # --- кто говорит ---

    def _do_speakers(self, gid: str):
        """Разобрать реплики по голосам (ECAPA + кластеры + имена от языковой модели) и сохранить предложение."""
        from . import judge, speakers, tts
        p, report = self.project(gid), self._progress(gid)
        if not judge.ecapa_ready():
            raise RuntimeError("Нужна модель отпечатка голоса ECAPA — «Система и нейросети»")
        self._release_translator()
        tts.unload()
        have = speakers.embed_all(p, report, self.cancel_flag.is_set)
        judge.unload()
        if self._checkpoint():
            return
        report("Кто говорит: группирую голоса и подбираю имена…")
        tr = self._translator_for(gid) if self._director_ready(gid) or any(
            __import__("ruvoice.translate", fromlist=["x"])._model_path(k) for k in ("qwen3-14b", "qwen3-8b", "qwen3-4b")) else None
        prop = speakers.propose(p, have, tr, p.get("game_name", ""))
        self._release_translator()
        p.set("speaker_proposal", prop)
        self._finish(gid, f"Найдено голосов: {len(prop['voices'])} (реплик в них {prop['covered']} из {prop['total']}) — "
                          "проверьте имена и примените")

    def _auto_speakers(self, gid: str):
        """Кто говорит — сам, без участия пользователя (часть подготовки, один раз на проект).

        Группы из файлов многих игр — это разговоры, а не люди (в Sekiro в разговоре с Эммой звучит и Волк),
        поэтому голос «плавал»: профиль Эммы собирался и из реплик Волка. Здесь реплики раскладываются по
        голосам (speakers.propose), и применяется надёжная часть: главный герой (сквозной голос, который звучит
        во многих разговорах) и объединение групп с одним и тем же голосом (NPC в разных разговорах). Прочие
        сквозные голоса (часто — смесь похожих голосов, например стоны раненых) не трогаются.
        Если адаптер знает говорящих точно (project meta speakers_reliable), шаг пропускается."""
        from . import judge, speakers, translate, tts
        p, report = self.project(gid), self._progress(gid)
        if p.get("speakers_applied") or p.get("speakers_reliable") or not judge.ecapa_ready():
            return
        if len(p.characters()) < 2:
            p.set("speakers_applied", {"at": time.time(), "voices": 0, "moved": 0, "skipped": "один персонаж"})
            return
        self._release_translator()
        tts.unload()
        have = speakers.embed_all(p, report, self.cancel_flag.is_set)
        judge.unload()
        if self._checkpoint():
            return
        report("Кто говорит: раскладываю реплики по голосам…")
        tr = None
        if any(translate._model_path(k) for k in translate.MODELS):
            try:
                tr = self._translator_for(gid)
            except Exception as e:
                print(f"кто говорит: без имён от языковой модели ({e})")
        prop = speakers.propose(p, have, tr, p.get("game_name", ""))
        self._release_translator()
        skip = {v["key"] for v in prop["voices"] if v.get("kind") == "recurring" and not v.get("hero")}
        moved = speakers.apply(p, prop, {}, skip)
        attached = speakers.attach_rest(p, have)  # остатки: явно чужие реплики — к ближайшему голосу
        p.set("speakers_applied", {**(p.get("speakers_applied") or {}), "attached": attached})
        hero = next((v["name"] for v in prop["voices"] if v.get("hero")), None)
        print(f"кто говорит: перенесено {moved} реплик, дораскладка {attached}, голосов {len(prop['voices']) - len(skip)}"
              + (f", главный герой — {hero}" if hero else ""))
        report(f"Кто говорит: реплики разложены по голосам" + (f" (главный герой — {hero})" if hero else ""))

    # --- указание к реплике от пользователя ---

    def _do_redirect(self, gid: str, ids: list[str]):
        """Переозвучить реплики по указанию пользователя (info.user_note): режиссёр переводит указание в подачу
        (пунктуация, выразительность, темп), затем озвучка с планом и проверка контролёром."""
        from . import director
        p, report = self.project(gid), self._progress(gid)
        lines = p.lines(ids=ids)
        tr = self._translator_for(gid) if self._director_ready(gid) else None
        for l in lines:
            info = dict(l["info"] or {})
            note = info.get("user_note") or ""
            plan = {"round": int((info.get("fix") or {}).get("round") or 0) + 1, "problems": ["user"], "extra": 3,
                    "plan": f"По вашему указанию: «{note}»", "steps": []}
            if tr is not None:
                d = director.fix(tr, spoken_line(l), f"Указание режиссёра-человека: {note}", info.get("delivery"))
                if d:
                    plan["delivery"] = d
                    plan["temperature"] = d.get("temperature")
                    plan["plan"] += f"; подача: «{d['note']}»"
            info["fix"] = plan
            p.update_line(l["id"], info=info, status="translated" if l["status"] in ("generated", "approved", "rejected", "error") else l["status"])
        self._release_translator()
        self._do_generate(gid, ids=ids, fix=True)

    # --- экспорт / импорт ---

    def _do_export(self, gid: str, only_approved: bool = False):
        from . import package
        from .paths import DATA_DIR
        p = self.project(gid)
        path = package.export_project(p, self._game(gid), self._adapter(gid).id, DATA_DIR / "exports",
                                      self._progress(gid), only_approved=only_approved)
        p.set("last_export", {"path": str(path), "at": time.time(), "mb": round(path.stat().st_size / 2**20, 1)})
        self._finish(gid, f"Озвучка сохранена в пакет: {path.name} ({path.stat().st_size / 2**20:.0f} МБ)")

    def _do_import(self, gid: str, path: str):
        """Импорт пакета: при необходимости сначала извлечь реплики из игры, затем положить русскую озвучку."""
        from . import package
        p = self.project(gid)
        if not p.get("extracted_at") or not p.stats()["total"]:
            self._do_extract(gid)
            self._do_translate(gid)
        if self._checkpoint():
            return
        res = package.import_package(p, Path(path), self._progress(gid))
        p.set("prepared_at", p.get("prepared_at") or time.time())
        p.set("last_import", {**res, "at": time.time(), "file": Path(path).name})
        miss = f", не нашлось в этой версии игры: {res['missing']}" if res["missing"] else ""
        self._finish(gid, f"Импортировано реплик с озвучкой: {res['audio']} из {res['matched']}{miss}. "
                          "Послушайте и нажмите «Установить в игру»")

    def _do_clear_dub(self, gid: str, restore: bool = False):
        p = self.project(gid)
        installed = self._adapter(gid).is_installed(p, self._game(gid)) or p.get("installed_at")
        if installed:
            if not restore:
                raise RuntimeError("Озвучка уже установлена. Обновите проект и подтвердите возврат оригинала.")
            self._do_uninstall(gid)
        self._progress(gid)("Удаление записей и проб…")
        p.clear_dub()
        self._finish(gid, "Оригинал восстановлен, записи и пробы удалены" if installed else
                     "Записи и пробы удалены. Переводы и голоса сохранены")

    def _do_uninstall(self, gid: str):
        p = self.project(gid)
        adapter, game = self._adapter(gid), self._game(gid)
        adapter.uninstall(p, game, self._progress(gid))
        if adapter.is_installed(p, game):
            raise RuntimeError("Не удалось вернуть оригинал. Записи проекта сохранены.")
        p.set("installed_at", None)
        p.set("installed_count", 0)
        self._finish(gid, "Русская озвучка удалена, игра вернулась к оригиналу")


def _clean_ru(text: str) -> str:
    """Убрать ремарки в скобках «(Усмехается) Вот подожди» и служебные теги; если после этого пусто — оставить как было."""
    import re
    t = re.sub(r"\s*[\(\[<][^\)\]>]{0,60}[\)\]>]\s*", " ", text or "")
    t = re.sub(r"\s+", " ", t).strip()
    return t if re.search(r"[А-Яа-яЁёA-Za-z]", t) else (text or "").strip()


NOTE_RULES = [  # ключевые слова комментария → параметры (темп ×, высота в полутонах, температура)
    (("медленн", "неторопл", "спокойн", "размерен"), {"speed": 0.92, "temperature": 0.7}),
    (("быстр", "торопл", "энергичн"), {"speed": 1.08}),
    (("ниже", "груб", "басов", "старше", "хрипл"), {"pitch": -2}),
    (("выше", "звонч", "моложе", "детск"), {"pitch": 2}),
    (("эмоциональн", "живее", "ярче", "выразительн"), {"temperature": 0.95}),
    (("ровн", "монотон", "сдержан", "холодн"), {"temperature": 0.65}),
]


def _parse_note(note: str | None) -> dict:
    """Комментарий пользователя к персонажу → что можно применить к текущему движку речи.
    Для CustomVoice текст уходит в инструкцию целиком; для основной модели (ru) и Silero инструкций нет,
    поэтому понимаются ключевые слова: темп, высота, выразительность."""
    out: dict = {}
    t = (note or "").strip().lower()
    if not t:
        return out
    out["text"] = note.strip()
    for keys, prm in NOTE_RULES:
        if any(k in t for k in keys):
            for k, v in prm.items():
                if k == "pitch":
                    out["pitch"] = out.get("pitch", 0) + v
                elif k == "speed":
                    out["speed"] = out.get("speed", 1.0) * v
                else:
                    out[k] = v
    import re as _re
    m = _re.search(r"(?:на|на )?\s*([+-]?\d+)\s*(?:полутон|пт)", t)  # «ниже на 3 полутона»
    if m:
        v = int(m.group(1))
        out["pitch"] = -abs(v) if "ниж" in t else abs(v)
    return out


def _is_sfx_text(text: str | None) -> bool:
    """«(Cough, cough...)», «[Explosion]», «*cheers*», «AHHHH…» — ремарки и крики, а не речь: такие не озвучиваем."""
    import re
    t = (text or "").strip()
    if not t:
        return False
    if t[0] in "([*<" and t[-1] in ")]*>":
        return True
    letters = re.sub(r"[^A-Za-zА-Яа-яЁё]", "", t)
    return len(letters) >= 6 and len(set(letters.lower())) <= 2  # «AHHHHH», «Mmmm»


def line_seed(line_id: str, take: int, k: int) -> int:
    """Зерно варианта k реплики при прогоне take: повторная озвучка даёт тот же результат, «переделать пробы»
    (другой take) — другой."""
    import zlib
    return (zlib.crc32(line_id.encode("utf-8")) ^ (100003 * (take + 1) + 977 * k)) & 0x7FFFFFFF


def _safe(s: str) -> str:
    """Имя файла из произвольной строки: латиница как есть, остальное (кириллица) — через короткий хэш,
    чтобы «Аликс» и «Барни» не превращались в одно и то же имя."""
    import hashlib
    import re
    ascii_part = re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")
    if ascii_part == re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_") and all(ord(ch) < 128 for ch in s):
        return ascii_part or "x"
    return f"{ascii_part or 'x'}-{hashlib.sha1(s.encode('utf-8')).hexdigest()[:8]}"
