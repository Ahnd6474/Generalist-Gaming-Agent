"""Run the data pipeline tests in its dedicated audit environment."""
import sys
import unittest
from collect import ROOT,DATA,atomic_json,stamp

def main():
    suite=unittest.TestSuite()
    for pattern in ['test_audit.py','test_miniwob.py','test_png_repairs.py','test_resume.py','test_selection.py']:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    atomic_json(DATA/'audit/code_tests.json',dict(updated_utc=stamp(),scope='Data audit, correction, loader and download recovery tests',
        python=sys.version.split()[0],tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),passed=result.wasSuccessful()))
    if not result.wasSuccessful():raise SystemExit(1)

if __name__=='__main__':main()
