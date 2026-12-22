"""Approved compatibility revisions for existing 40H checkpoints.

Only the exact reviewed source bytes map to the original scientific hashes.
The reader accepts either covariance layout, and the report isolates outcome
fields from the parent feature columns.
"""

APPROVED_REVISIONS = {
    'src/stats/structured40h_data.py': (
        'a549a857b30160b1f00853cc1ea704ce10af4e94bf5794eb69a85a286b2374b6',
        '8b4e975bb93eddf76d0a23b83d9e65c990a3942a0aaa290f4fecb75acdde7e26'),
    'src/stats/structured40h_work.py': (
        'fb709182e31fc6b7f69eaacd0fdc7a158157c4f0a9a73b8bf84853c35d0287f4',
        '66143ab3b172ba1bee50bd1fb5b504cbd27445567857f77b02eec40046c8fec0'),
    'src/stats/structured40h_report.py': (
        '10b278b801b8ea9045521f061e1dabaa0085fc9defe7d82bc8a635b18d90ecae',
        '344b9e6aba8d07fc492fb83ae6609226729a280f578cf298c1e060ebd78edefb'),
}


def compatible_hash(path, actual):
    revision = APPROVED_REVISIONS.get(path)
    if revision is not None and actual == revision[1]:
        return revision[0]
    return actual
