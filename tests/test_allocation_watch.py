from datetime import datetime,timezone,timedelta
import unittest
from scripts.watch_branch_sft_round import allocation_watch


class AllocationWatchTests(unittest.TestCase):
    def test_repeated_status_checks_are_not_reported_as_worker_progress(self):
        start=datetime(2026,12,26,tzinfo=timezone.utc)
        a=allocation_watch(start.isoformat(),start+timedelta(minutes=10),0)
        b=allocation_watch(start.isoformat(),start+timedelta(minutes=40),0)
        self.assertFalse(a['no_progress_warning']);self.assertTrue(b['no_progress_warning'])
        self.assertFalse(b['worker_assignment_confirmed']);self.assertFalse(b['automatic_resubmission'])

    def test_unknown_submission_time_does_not_invent_an_expiry(self):
        result=allocation_watch(None,datetime.now(timezone.utc),0)
        self.assertIsNone(result['seconds_since_submission']);self.assertFalse(result['no_progress_warning'])


if __name__=='__main__':unittest.main()
