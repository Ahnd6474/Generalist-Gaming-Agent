import unittest
from scripts.kaggle_run_identity import session_from_location


class SessionIdentityTests(unittest.TestCase):
    def test_uses_actual_run_id_instead_of_the_human_version_number(self):
        self.assertEqual(session_from_location('/v1/kernels/output/download_zip/388064506'),388064506)
        self.assertEqual(session_from_location('https://api.kaggle.com/api/v1/kernels/output/download_zip/388064506'),388064506)

    def test_rejects_foreign_hosts_zero_and_unrelated_routes(self):
        for location in ['https://example.com/v1/kernels/output/download_zip/388064506',
                         '/v1/kernels/output/download_zip/0','/v1/kernels/pull/owner/slug']:
            with self.subTest(location=location),self.assertRaises(ValueError):session_from_location(location)
