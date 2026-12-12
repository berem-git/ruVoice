"""Сводка проекта (GET /api/projects/{gid}) на настоящем проекте: студия строится по ней целиком."""
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ruvoice import cleanup
from ruvoice.api_dub import create_router

try:
    from tests.test_pipeline_v2 import PlanCase
except ImportError:  # discover -s tests
    from test_pipeline_v2 import PlanCase


class RecheckTests(unittest.TestCase):
    def test_manual_analysis_reports_changes_and_preserves_last_good_result(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from ruvoice.api import create_app
        from ruvoice.library import Library
        from ruvoice.jobs import Jobs

        with TemporaryDirectory() as temp:
            folder = Path(temp) / "game"
            folder.mkdir()
            lib = Library(Path(temp) / "library.json")
            game = lib.add_manual(str(folder))
            url = f"/api/games/{game['id']}/analyze"
            with TestClient(create_app(lib, Jobs(lib))) as client:
                self.assertTrue(client.post(url).json()["changed"])
                self.assertFalse(client.post(url).json()["changed"])
                (folder / "game.exe").touch()
                result = client.post(url).json()
                self.assertTrue(result["changed"])
                self.assertEqual(result["files"], 1)
                folder.rename(Path(temp) / "moved")
                self.assertEqual(client.post(url).status_code, 404)
                self.assertEqual(game["analysis"]["files"], 1)


class ProjectInfoTests(PlanCase):
    def setUp(self):
        super().setUp()
        lib = Mock()
        lib.get.return_value = {"id": self.gid, "name": "Игра", "path": self.tmp.name}
        self.jobs.lib = lib
        self.jobs.current = None
        app = FastAPI()
        app.include_router(create_router(lib, self.jobs))
        self.client = TestClient(app)
        self.client.__enter__()
        self.patch_adapter = patch("ruvoice.adapters.for_game", return_value=None)
        self.patch_adapter.start()

    def tearDown(self):
        self.patch_adapter.stop()
        self.client.__exit__(None, None, None)
        super().tearDown()

    def test_settings_api_accepts_only_user_choices(self):
        before = self.jobs.settings(self.gid)
        res = self.client.post(f"/api/projects/{self.gid}/settings",
                               json={"glossary": "Leon = Леон", "quality": "fast", "timbre_level": "off", "effects_mode": "dry"})
        self.assertEqual(res.status_code, 200, res.text)
        s = self.jobs.settings(self.gid)
        self.assertEqual(s["glossary"], "Leon = Леон")
        for key in ("quality", "timbre_level", "effects_mode"):
            self.assertEqual(s[key], before[key], key)

    def test_info_reports_purge_estimate_and_state(self):
        res = self.client.get(f"/api/projects/{self.gid}")
        self.assertEqual(res.status_code, 200, res.text)
        info = res.json()
        self.assertTrue(info["exists"])
        self.assertIsNone(info["originals_purged"])
        self.assertGreater(info["purge_estimate_mb"], 0)
        self.assertEqual(info["settings"]["after_install"], "minimum")
        cleanup.purge_originals(self.p.dir)
        self.p.set("originals_purged", {"at": 1.0, "bytes": 2 ** 20})
        info = self.client.get(f"/api/projects/{self.gid}").json()
        self.assertEqual(info["originals_purged"]["bytes"], 2 ** 20)
        self.assertEqual(info["purge_estimate_mb"], 0)


if __name__ == "__main__":
    unittest.main()
