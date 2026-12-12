"""Пауза и «остановить и удалить озвучку» (спецификация 2026-11-08, часть D)."""
import threading
import unittest
from unittest.mock import patch

from ruvoice import audio

try:
    from tests.test_pipeline_v2 import PlanCase, tone
except ImportError:  # discover -s tests
    from test_pipeline_v2 import PlanCase, tone


class PauseTests(PlanCase):
    def test_pause_blocks_checkpoint_until_resume_and_cancel_wins(self):
        jobs = self.jobs
        jobs.current = self.gid
        jobs.pause(self.gid)
        self.assertTrue(jobs.status(self.gid)["paused"])
        done = []
        t = threading.Thread(target=lambda: done.append(jobs._checkpoint()), daemon=True)
        t.start()
        t.join(0.4)
        self.assertTrue(t.is_alive(), "на паузе контрольная точка должна ждать")
        jobs.resume(self.gid)
        t.join(3)
        self.assertEqual(done, [False])
        self.assertFalse(jobs.status(self.gid)["paused"])
        jobs.pause(self.gid)
        jobs.cancel_flag.set()
        self.assertTrue(jobs._checkpoint(), "отмена не ждёт конца паузы")
        self.assertFalse(jobs.status(self.gid)["paused"], "отмена снимает паузу")

    def test_pause_only_applies_to_the_running_project(self):
        self.jobs.current = "other:game"
        self.jobs.pause(self.gid)
        self.assertFalse(self.jobs.status(self.gid)["paused"])

    def test_generate_stops_at_checkpoint(self):
        calls = []

        def checkpoint():
            calls.append(1)
            return len(calls) > 2  # после двух пачек — остановка
        with patch.object(self.jobs, "_checkpoint", side_effect=checkpoint):
            self.jobs._do_generate(self.gid)
        generated = self.p.count(status="generated")
        self.assertGreater(generated, 0)
        self.assertLess(generated, 22, "озвучка должна останавливаться на контрольной точке между пачками")


class StopDeleteTests(PlanCase):
    def setUp(self):
        import queue
        super().setUp()
        self.jobs.q = queue.Queue()  # cancel() чистит очередь

    def test_stop_delete_reverts_only_lines_of_this_run(self):
        self.p.gen_dir.mkdir(parents=True, exist_ok=True)
        audio.write(self.p.gen_dir / "h00.wav", tone(1.0), 16000)
        self.p.update_line("h00", gen="gen/h00.wav", status="generated")
        self.jobs._do_generate(self.gid, ids=["h01", "h02"])
        self.assertEqual(sorted(self.jobs.state[self.gid]["produced"]), ["h00", "h01", "h02"])
        self.jobs.current = self.gid
        self.jobs.stop_delete(self.gid)
        self.assertTrue(self.jobs.cancel_flag.is_set())
        self.assertTrue(self.jobs.state[self.gid]["purge"])
        n = self.jobs._purge_run(self.gid)
        self.assertEqual(n, 3)
        for lid in ("h01", "h02"):
            l = self.p.line(lid)
            self.assertEqual((l["status"], l["gen"]), ("translated", None))
            self.assertFalse((self.p.gen_dir / f"{lid}.wav").exists())
        kept = self.p.line("h00")
        self.assertEqual((kept["status"], kept["gen"]), ("generated", "gen/h00.wav"))
        self.assertTrue((self.p.gen_dir / "h00.wav").exists())
        self.assertFalse((self.p.gen_dir / "h00-updated.wav").exists())
        self.assertIn("удалена", self.jobs.state[self.gid]["message"])
        self.assertEqual(self.jobs.state[self.gid]["produced"], [])

    def test_plain_cancel_keeps_produced_lines(self):
        self.jobs._do_generate(self.gid, ids=["h01"])
        self.jobs.current = self.gid
        self.jobs.cancel(self.gid)
        self.assertFalse(self.jobs.state[self.gid].get("purge"))
        self.assertEqual(self.jobs._purge_run(self.gid), 0)
        self.assertEqual(self.p.line("h01")["status"], "generated")


class RemoveDubTests(PlanCase):
    def setUp(self):
        super().setUp()
        from ruvoice.adapters.reengine import REEngineAdapter
        self.adapter = REEngineAdapter()
        self.jobs._adapter = lambda gid: self.adapter
        self.jobs._game = lambda gid: {"path": str(self.p.dir)}
        self.record = self.p.gen_dir / "h00.wav"
        self.sample = self.p.dir / "samples" / "hero" / "h00.wav"
        for path in (self.record, self.sample):
            audio.write(path, tone(1), 16000)
        self.p.set("samples", {"chars": [{"items": [{"file": "samples/hero/h00.wav"}]}]})
        self.p.set("voices", {"hero": {"trained": True}})
        self.p.update_line("h00", gen="gen/h00.wav", status="approved", ru="Привет!",
                           info={"adaptation": "Привет.", "judge": {"score": 90}})

    def install_patch(self):
        path = self.p.dir / "re_chunk_000.pak.patch_001.pak"
        path.write_bytes(b"test patch" * 5)
        self.p.set("re_installed", {"patch": path.name, "placeholder": True})
        self.p.set("installed_at", 123)
        return path

    def test_clear_only_local_results(self):
        self.jobs._do_clear_dub(self.gid)
        self.assertFalse(self.record.exists() or self.sample.exists())
        self.assertTrue((self.p.orig_dir / "h00.wav").exists())
        self.assertTrue(self.p.get("voices")["hero"]["trained"])
        row = self.p.line("h00")
        self.assertEqual((row["status"], row["ru"], row["gen"]), ("translated", "Привет!", None))
        self.assertEqual(row["info"], {"adaptation": "Привет."})
        self.assertFalse(self.p.get("samples"))

    def test_restore_only_keeps_dubs(self):
        path = self.install_patch()
        self.jobs._do_uninstall(self.gid)
        self.assertEqual(path.read_bytes(), b"")
        self.assertTrue(self.record.exists() and self.sample.exists())

    def test_restore_before_clear(self):
        path = self.install_patch()
        with self.assertRaises(RuntimeError):
            self.jobs._do_clear_dub(self.gid)
        with patch.object(self.adapter, "uninstall", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.jobs._do_clear_dub(self.gid, restore=True)
        self.assertTrue(self.record.exists() and self.sample.exists())
        self.assertTrue(self.p.get("installed_at"))
        self.jobs._do_clear_dub(self.gid, restore=True)
        self.assertEqual(path.read_bytes(), b"")
        self.assertFalse(self.record.exists() or self.sample.exists())


if __name__ == "__main__":
    unittest.main()
