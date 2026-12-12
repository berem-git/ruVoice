"""Донорский банк: русские голоса-образцы для ступени 1 конвейера v2.

Произношение рождается от русского образца, а не от английской записи персонажа, поэтому акцент не
переносится; тембр персонажа добавляет ступень 2 (RVC). Банк лежит в ruvoice/donors (manifest.json + FLAC):
у каждого донора пол, возраст, высота голоса (f0) и клипы в трёх подачах — calm / angry / sad — одним и тем же
голосом. Донор подбирается персонажу один раз (по высоте голоса, затем по отпечатку ECAPA) и закрепляется в
проекте; сменить его можно вручную на экране «Голоса»."""
import json
import math
import time
from pathlib import Path

import numpy as np

BANK_DIR = Path(__file__).parent / "donors"
STYLES = ("calm", "angry", "sad")
ACTOR_STYLES = STYLES + ("happy", "fearful", "whisper", "shout")
BAND_SEMITONES = 4.0     # кандидаты — доноры в пределах стольких полутонов от голоса персонажа
REPICK_SEMITONES = 6.0   # закреплённый автоматически донор дальше этого от голоса персонажа подбирается заново
_STYLE_BY_EMOTION = {"angry": "angry", "disgust": "angry", "sad": "sad", "fearful": "sad"}
_emb_cache: dict[str, np.ndarray] = {}


def load(bank_dir=BANK_DIR) -> list[dict]:
    """Доноры из manifest.json (у каждого — путь к папке банка в поле dir); без банка — пустой список."""
    manifest = Path(bank_dir) / "manifest.json"
    if not manifest.is_file():
        return []
    try:
        data = json.loads(manifest.read_text("utf-8"))
    except (OSError, ValueError):
        return []
    entries = [{**d, "dir": str(bank_dir)} for d in data.get("donors", [])
            if d.get("id") and (d.get("clips") or {}).get("calm")]

    if Path(bank_dir) == BANK_DIR:
        from .paths import DATA_DIR
        for folder in sorted((DATA_DIR / "actors").glob("actor_*")):
            entries.extend(load(folder))
    return entries


def by_id(bank: list[dict], donor_id: str | None) -> dict | None:
    return next((d for d in bank if d["id"] == donor_id), None)


def style_for(emotion: str | None) -> str:
    """Подача донорского клипа по эмоции реплики: злость/отвращение → angry, грусть/страх → sad, иначе calm."""
    return _STYLE_BY_EMOTION.get((emotion or "").lower(), "calm")


def _clip(donor: dict, style: str) -> tuple[str, dict]:
    clips = donor.get("clips") or {}
    if style not in clips:
        style = "calm"
    return style, clips[style]


def clip_path(donor: dict, style: str, bank_dir=BANK_DIR) -> Path:
    style, clip = _clip(donor, style)
    return Path(donor.get("dir") or bank_dir) / clip["file"]


def reference(donor: dict, style: str, bank_dir=BANK_DIR) -> dict:
    """Образец для движка речи: русский клип с расшифровкой (ICL). Нет такой подачи — спокойная."""
    style, clip = _clip(donor, style)
    return {"audio": str(Path(donor.get("dir") or bank_dir) / clip["file"]), "text": clip.get("text") or "",
            "language": "ru", "speaker": None, "donor": donor["id"], "style": style}


def pitch_shift(char_f0: float, donor_f0: float) -> int:
    """Сдвиг высоты для переноса тембра (полутоны, ±12): от донора к персонажу; без высоты — 0."""
    if not char_f0 or not donor_f0:
        return 0
    return int(max(-12, min(12, round(12 * math.log2(char_f0 / donor_f0)))))


def _semitones(a: float, b: float) -> float:
    return abs(12 * math.log2(a / b))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def gender_for(f0: float | None) -> str | None:
    """Пол донора по высоте голоса персонажа: от 165 Гц — женские доноры (детские голоса тоже), ниже — мужские."""
    if not f0:
        return None
    return "female" if f0 >= 165 else "male"


def pick(bank: list[dict], f0: float, emb: np.ndarray | None, embed_fn) -> str | None:
    """Донор для голоса: сначала пол (по высоте), потом высота (±4 полутона, иначе три ближайших),
    среди них — похожесть ECAPA. Без отпечатка — ближайший по высоте; без высоты и отпечатка — первый мужской."""
    if not bank:
        return None
    g = gender_for(f0)
    bank = [d for d in bank if d.get("gender") == g] or bank
    with_f0 = [d for d in bank if d.get("f0")]
    cands = bank
    if f0 and with_f0:
        within = [d for d in with_f0 if _semitones(f0, d["f0"]) <= BAND_SEMITONES]
        cands = within or sorted(with_f0, key=lambda d: _semitones(f0, d["f0"]))[:3]
    if emb is None:
        if f0 and with_f0:
            return min(cands, key=lambda d: _semitones(f0, d["f0"]))["id"]
        return next((d["id"] for d in cands if d.get("gender") == "male"), cands[0]["id"])
    e = _unit(emb)

    def similarity(d: dict) -> float:
        key = str(clip_path(d, "calm"))
        if key not in _emb_cache:
            _emb_cache[key] = _unit(embed_fn(key))
        return float(np.dot(_emb_cache[key], e))
    return max(cands, key=similarity)["id"]


def _profile_embedding(jobs, p, char: str) -> np.ndarray | None:
    from . import judge
    prof = jobs.character_profile(p, char)
    if not prof or not judge.ecapa_ready():
        return None
    try:
        return np.asarray(judge.ecapa_embed([prof["audio"]])[0], dtype=np.float32)
    except Exception as e:
        print(f"донор для «{char}»: отпечаток профиля не посчитан ({e})")
        return None


def assigned(jobs, p, char: str) -> dict:
    """Закреплённый донор персонажа {"id", "pitch", "picked_at", "manual"}; подбирается один раз."""
    table = dict(p.get("donors") or {})
    bank = load()
    cur = table.get(char)
    f0 = float(jobs.profile_f0(p, char) or 0.0)
    known = by_id(bank, (cur or {}).get("id"))
    if known and (cur.get("manual") or not f0 or not known.get("f0")
                  or _semitones(f0, known["f0"]) <= REPICK_SEMITONES):
        return cur
    emb = _profile_embedding(jobs, p, char)
    from . import judge
    donor_id = pick([d for d in bank if d.get("gender") != "local"], f0, emb, lambda path: judge.ecapa_embed([str(path)])[0])
    if donor_id is None:
        raise RuntimeError("Донорский банк пуст: нет ruvoice/donors/manifest.json")
    donor = by_id(bank, donor_id)
    entry = {"id": donor_id, "pitch": pitch_shift(f0, float(donor.get("f0") or 0)), "picked_at": time.time(),
             "manual": False}
    table[char] = entry
    p.set("donors", table)
    return entry


def set_manual(jobs, p, char: str, donor_id: str) -> dict:
    """Донор, выбранный пользователем: закрепляется и не пересчитывается."""
    donor = by_id(load(), donor_id)
    if not donor:
        raise ValueError("Нет такого донора")
    f0 = float(jobs.profile_f0(p, char) or 0.0)
    table = dict(p.get("donors") or {})
    entry = {"id": donor_id, "pitch": pitch_shift(f0, float(donor.get("f0") or 0)), "picked_at": time.time(),
             "manual": True}
    table[char] = entry
    p.set("donors", table)
    return entry


def audition(jobs, p, char: str, lines: list[dict]):
    """Закрепить русский образец после проверки речи и тембра на нескольких репликах."""
    from . import audio, judge, pron, tts

    current = assigned(jobs, p, char)
    if current.get("manual") or current.get("audition") or len(lines) < 2:
        return
    if not pron.ready() or not judge.ecapa_ready():
        return
    target = jobs.profile_f0(p, char)
    if not target:
        return
    bank = load()
    first = by_id(bank, current["id"])
    alternatives = [d for d in bank if d["id"] != current["id"] and d.get("gender") == first.get("gender") and d.get("f0")]
    alternatives.sort(key=lambda d: _semitones(target, d["f0"]))
    texts = [line["ru"] for line in lines]
    limits = [max(3, float(line["duration"] or 2) * 2) + len(text) * .03 for line, text in zip(lines, texts)]
    best, best_score = first, -float("inf")
    for donor in [first, *alternatives[:4]]:
        if jobs._checkpoint():
            return
        ref = reference(donor, "calm")
        recordings = tts.synthesize("ru", texts, [ref] * len(texts), limits,
                                    {"temperature": .68, "subtalker_dosample": False}, seed=902)
        embeddings = judge.ecapa_embed([ref["audio"], *recordings])
        cer = [result["cer"] for result in pron.check(recordings, texts, mixed=False)]
        f0s = [v for v in (audio.f0_median(*w) for w in recordings) if v]
        pitches = [_semitones(target, v) for v in f0s]
        pairs = [float(a @ b) for i, a in enumerate(embeddings[1:]) for b in embeddings[i + 2:]]
        score = min(pairs) + .35 * float(np.mean(embeddings[1:] @ embeddings[0]))
        score -= 2 * float(np.mean(cer)) + .5 * max(cer)
        score -= .06 * float(np.mean(pitches)) if pitches else .4
        if len(f0s) > 1:
            score -= .06 * _semitones(max(f0s), min(f0s))
        if score > best_score:
            best, best_score = donor, score
        if (donor is first and len(f0s) == len(texts) and max(pitches) <= 3
                and min(pairs) >= .50 and float(np.mean(cer)) <= .05 and max(cer) <= .12):
            break
    if best_score == -float("inf"):
        return
    table = dict(p.get("donors") or {})
    table[char] = {**current, "id": best["id"], "pitch": pitch_shift(target, best["f0"]), "audition": 1}
    p.set("donors", table)
    print(f"Пробы русского образца «{char}»: {first['id']} → {best['id']}", flush=True)


def acting_reference(base, params, delivery):
    """Выбираем только подачу того же актёра. При неопределённости сохраняем базовую."""
    if not base.get("donor"):
        return base
    style = delivery.get("style")
    if style not in ACTOR_STYLES:
        emotion = params.get("emotion") if params.get("emotion_conf", 0) >= 0.65 else None
        style = emotion if emotion in ACTOR_STYLES else style_for(emotion)
    if style == "calm":
        return base
    donor = by_id(load(), base["donor"])
    if not donor:
        return base
    if style == "shout" and style not in donor["clips"]:
        style = "angry"
    return reference(donor, style) if style in donor["clips"] else base


def import_actor(name, recordings):
    """Локальные записи с расшифровками. В банк попадает только полностью проверенный комплект."""
    import base64
    import io
    import tempfile
    import uuid
    import soundfile as sf
    from . import audio
    from .paths import DATA_DIR

    if not name.strip() or len(name) > 50 or not isinstance(recordings, dict) or "calm" not in recordings:
        raise ValueError("Укажите имя и добавьте спокойную запись")
    root = DATA_DIR / "actors"
    root.mkdir(parents=True, exist_ok=True)
    key = "actor_" + uuid.uuid4().hex
    clips = {}
    with tempfile.TemporaryDirectory(dir=root) as work:
        folder = Path(work) / "voice"
        folder.mkdir()
        for style, rec in recordings.items():
            if style not in ACTOR_STYLES or not isinstance(rec, dict):
                raise ValueError("Неизвестный тип записи")
            text, content = rec.get("text"), rec.get("audio")
            if not isinstance(text, str) or not 2 <= len(text.strip()) <= 500 or not isinstance(content, str) or len(content) > 8400000:
                raise ValueError("Для каждого файла нужна расшифровка. Размер файла до 6 МБ")
            with sf.SoundFile(io.BytesIO(base64.b64decode(content, validate=True))) as f:
                sr = f.samplerate
                if f.format not in ("FLAC", "WAV", "WAVEX") or not 16000 <= sr <= 96000 or f.channels > 2 or not 2 <= len(f)/sr <= 15:
                    raise ValueError("Нужен WAV или FLAC от 2 до 15 секунд, 16–96 кГц, моно или стерео")
                wav = f.read(dtype="float32", always_2d=True).mean(axis=1)
            if not np.isfinite(wav).all() or np.max(np.abs(wav)) < 0.01:
                raise ValueError("Проверьте уровень записи")
            wav = audio.resample(wav, sr, 24000)
            if style == "calm":
                f0 = round(audio.f0_median(wav, 24000), 1)
                if not f0:
                    raise ValueError("Не удалось определить высоту спокойного голоса")
            sf.write(folder / (style + ".flac"), wav, 24000)
            clips[style] = {"file": style + ".flac", "text": text.strip()}
        actor = {"id": key, "name": name.strip(), "gender": "local", "age": "adult", "f0": f0, "clips": clips}
        (folder / "manifest.json").write_text(json.dumps({"donors": [actor]}, ensure_ascii=False), "utf8")
        folder.rename(root / key)
    return key
