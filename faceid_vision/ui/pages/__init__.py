"""Desktop UI pages for FaceID Vision."""

from faceid_vision.ui.pages.dashboard_page import DashboardPage
from faceid_vision.ui.pages.devices_page import DevicesPage
from faceid_vision.ui.pages.live_page import LiveRecognitionPage
from faceid_vision.ui.pages.login_page import LoginPage
from faceid_vision.ui.pages.profiles_page import ProfilesPage
from faceid_vision.ui.pages.register_page import RegisterFacePage
from faceid_vision.ui.pages.settings_page import SettingsPage
from faceid_vision.ui.pages.sync_page import SyncPage

__all__ = [
    "LoginPage",
    "DashboardPage",
    "LiveRecognitionPage",
    "RegisterFacePage",
    "ProfilesPage",
    "SyncPage",
    "DevicesPage",
    "SettingsPage",
]
