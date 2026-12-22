from src.utils.hfdg38_environment import configure
configure()
import tempfile
from pathlib import Path
import unittest
from src.utils.hfdg38_checkpoint import column_cache


class CheckpointTests(unittest.TestCase):
    def test_completed_columns_resume_and_configuration_is_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'edge.pkl'; first=column_cache(path,'same')
            self.assertEqual(first('base',lambda:3),3); self.assertEqual(first('c0',lambda:4),4)
            again=column_cache(path,'same')
            self.assertEqual(again('base',lambda:self.fail('repeated base')),3)
            self.assertEqual(again('c0',lambda:self.fail('repeated column')),4)
            self.assertEqual(again('c1',lambda:5),5)
            with self.assertRaises(ValueError):
                column_cache(path,'different')


if __name__=='__main__':
    unittest.main()
