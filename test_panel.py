import errno
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from panel import ASSETS, PANEL_ID, Gallery, PanelHandler, main, panel_running


class TestPanelStartup(unittest.TestCase):
    @patch("panel.HTTPConnection")
    def test_identify_panel(self, connection):
        response = connection.return_value.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.getheader.return_value = PANEL_ID
        self.assertTrue(panel_running(8765))
        response.getheader.return_value = "other-project"
        self.assertFalse(panel_running(8765))
        response.getheader.return_value = None
        response.read.return_value = b"other service"
        self.assertFalse(panel_running(8765))
        response.read.return_value = (ASSETS / "panel.js").read_bytes()
        self.assertTrue(panel_running(8765))
        connection.return_value.request.side_effect = TimeoutError()
        self.assertFalse(panel_running(8765))

    @patch("panel.make_server", side_effect=OSError(errno.EADDRINUSE, "busy"))
    @patch("panel.panel_running", return_value=True)
    @patch("panel.webbrowser.open")
    def test_reuse_or_report_conflict(self, browser, running, server):
        argv = ["panel.py", "--port", "8766"]
        with patch("sys.argv", argv), redirect_stdout(StringIO()):
            main()
        browser.assert_called_once_with("http://127.0.0.1:8766/")
        browser.reset_mock()
        with patch("sys.argv", argv + ["--no-open"]), redirect_stdout(StringIO()):
            main()
        running.return_value = False
        with patch("sys.argv", argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main()
        browser.assert_not_called()


class TestPanel(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / "input"
        self.gallery = Gallery(self.folder)
        self.photo = self.folder / "Półka #1.jpeg"
        image = Image.new("RGB", (800, 600), "orange")
        exif = Image.Exif()
        exif[274] = 6
        image.save(self.photo, exif=exif)
        self.key = self.gallery.listing()["photos"][0]["id"]

    def make_symlink(self, link, target, *, directory=False):
        try:
            link.symlink_to(target, target_is_directory=directory)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows nie zezwala na tworzenie dowiązań symbolicznych.")
            raise

    def test_only_direct_photos_and_exif(self):
        (self.folder / "notes.txt").touch()
        (self.folder / ".hidden.jpg").touch()
        (self.folder / "sub").mkdir()
        (self.folder / "sub/photo.png").touch()
        self.assertEqual(len(self.gallery.listing()["photos"]), 1)
        mime, data = self.gallery.picture(self.key, False)
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual(data, self.photo.read_bytes())
        _, thumb = self.gallery.picture(self.key, True)
        with Image.open(BytesIO(thumb)) as image:
            self.assertEqual(image.size, (180, 240))
        with self.subTest(symlink="photo"):
            self.make_symlink(self.folder / "link.jpg", self.photo)
            self.assertEqual(len(self.gallery.listing()["photos"]), 1)

    def test_move_restore_after_restart_and_stale_request(self):
        original = self.photo.read_bytes()
        moved = self.gallery.move(self.key, False)
        self.assertFalse(self.photo.exists())
        with self.assertRaises(FileNotFoundError):
            self.gallery.move(self.key, False)
        reopened = Gallery(self.folder)
        self.assertEqual(reopened.listing(), {"photos": [], "trash": [moved]})
        reopened.move(moved["id"], True)
        self.assertEqual(self.photo.read_bytes(), original)
        self.assertEqual(reopened.listing()["trash"], [])

    def test_existing_file_never_overwritten(self):
        original = self.photo.read_bytes()
        moved = self.gallery.move(self.key, False)
        self.photo.write_bytes(b"second")
        with self.assertRaises(FileExistsError):
            self.gallery.move(moved["id"], True)
        self.assertEqual(self.photo.read_bytes(), b"second")
        self.assertEqual((self.gallery.trash / self.photo.name).read_bytes(), original)

    def test_changed_files_and_symlinks(self):
        with self.assertRaises(FileNotFoundError):
            self.gallery.move("../input/" + self.photo.name, False)
        self.photo.write_bytes(b"changed")
        with self.assertRaises(FileNotFoundError):
            self.gallery.move(self.key, False)
        self.assertTrue(self.photo.exists())
        with self.subTest(symlink="trash"):
            self.make_symlink(self.gallery.trash, self.root, directory=True)
            with self.assertRaises(ValueError):
                self.gallery.listing()

    def test_post_requires_local_origin(self):
        handler = object.__new__(PanelHandler)
        handler.server = type("Server", (), {"server_port": 8765, "gallery": self.gallery})()
        handler.command = "POST"
        handler.path = "/api/remove/" + self.key
        handler.headers = {"Host": "127.0.0.1:8765", "Origin": "https://example.com", "X-Panel": "1"}
        with patch.object(handler, "reply") as reply:
            handler.do_POST()
            self.assertEqual(reply.call_args.args[0], 403)
            self.assertTrue(self.photo.exists())
            handler.headers["Origin"] = "http://127.0.0.1:8765"
            handler.do_POST()
            self.assertEqual(reply.call_args.args[0], 200)
            self.assertFalse(self.photo.exists())
