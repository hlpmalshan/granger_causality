from src.utils.dntk38_environment import configure
configure()
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.utils.dntk38_io import unit,path_cache
from src.utils.qshrink38_io import atomic_json
from src.stats.gp_moment_meg_support import file_hash
from src.stats.dntk38_resume import AUTHORIZATION,_legacy
from src.stats.dntk38_group_resume import SNAPSHOT


class GroupResumeTests(unittest.TestCase):
    def test_two_legacy_digests_and_latest_partial_path_are_reused_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); identity=dict(G='same',method='GROUP')
            unit(root,'original','POST_done',lambda:dict(completed=True,G=np.eye(2)))
            unit(root,'lasso_revision','FIT_done',lambda:dict(completed=True,A=np.ones(2)))
            initial=path_cache(root,'lasso_revision','partial',identity)
            initial(.5,lambda:dict(theta=np.array([.1,.2]),row={}))
            pointer=root/'checkpoints'/'partial'/'path.pkl.model.json'; record=json.loads(pointer.read_text()); old_hash=file_hash(pointer)
            snapshot=dict(legacy_digest='lasso_revision',artifacts={
                'POST_done':dict(SHA256=file_hash(root/'artifacts'/'POST_done.pkl'),digest='original'),
                'FIT_done':dict(SHA256=file_hash(root/'artifacts'/'FIT_done.pkl'),digest='lasso_revision')},
                checkpoints={'partial':dict(pointer_SHA256=old_hash,state_file=record['state_file'],state_SHA256=record['state_SHA256'],
                    logical_name='path.pkl',digest='lasso_revision')})
            atomic_json(snapshot,root/SNAPSHOT)
            atomic_json(dict(new_digest='group_revision',snapshot_file=SNAPSHOT,snapshot_SHA256=file_hash(root/SNAPSHOT)),root/AUTHORIZATION)
            _legacy.cache_clear()
            unit(root,'group_revision','POST_done',lambda:self.fail('Posterior recomputed'))
            unit(root,'group_revision','FIT_done',lambda:self.fail('Estimate recomputed'))
            cache=path_cache(root,'group_revision','partial',identity)
            cache(.5,lambda:self.fail('Accepted point recomputed'))
            cache.save_initial(.25,dict(theta=np.array([.15,.25]),iteration_offset=412))
            resumed=path_cache(root,'group_revision','partial',identity)
            self.assertEqual(resumed.initial_for(.25)['iteration_offset'],412)
            np.testing.assert_array_equal(resumed.initial_for(.25)['theta'],[.15,.25])
            self.assertEqual(file_hash(pointer),old_hash)


if __name__=='__main__':
    unittest.main()
