import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from emime_channels import transmit
import gain_sweep as g


class GainTest(unittest.TestCase):
    x = (.12*np.sin(2*np.pi*440*np.arange(32000)/16000)).astype('f')

    def test_window(self):
        np.testing.assert_array_equal(g.window(np.pad(self.x,10)),self.x)
        np.testing.assert_array_equal(g.window(self.x[:16000]),np.tile(self.x[:16000],2))

    def test_grid(self):
        w,meta = g.render(self.x,transmit)
        self.assertEqual(w.shape,(28,32000))
        for y,m in zip(w,meta):
            self.assertLess(m['peak'],1)
            if m['level'] and (m['arm']=='wide16' or m['arm'].startswith('post')):
                self.assertAlmostEqual(g.db(y),m['level'],places=5)
        for law in ('mulaw','alaw'):
            a = transmit(g.scale(self.x,g.REF),law).wave
            for y,m in zip(w,meta):
                if m['arm']=='post_'+law:
                    np.testing.assert_allclose(y,g.scale(a,m['level']),atol=1e-7)

    def test_invalid(self):
        for x in (np.zeros(20),[np.nan],[1.0],[],np.eye(2),np.r_[.7,np.zeros(31999)]):
            with self.assertRaises(g.Exclude):
                g.render(x,transmit)

    def test_saturation(self):
        def saturated(x,arm):
            return g.SimpleNamespace(wave=x,pcm_saturated=1)
        with self.assertRaisesRegex(g.Exclude,'pcm_saturation'):
            g.render(self.x,saturated)

    def test_analysis(self):
        _,meta = g.render(self.x,transmit)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rows = [dict(**m,real=r,clip=str(r),group='test',prompt='a',corpus='MiniIMin',
                         model='aasist',threshold=0,excluded='',
                         score=(m['level'] or -30)+30 if r else -1)
                    for r in [0,1] for m in meta]
            f = p/'MiniIMin_aasist.csv'
            pd.DataFrame(rows).to_csv(f,index=False)
            g.analyze(p)
            c = pd.read_csv(p/'curves.csv')
            self.assertTrue((c.query('real==1 and level < -30').to_fake==1).all())
            self.assertTrue((c.query('level == -30').flip_rate==0).all())
            self.assertTrue((c.query('real == 0').error_rate==0).all())
            self.assertTrue((pd.read_csv(p/'rank.csv').query('level==-30')['rank']==1).all())
            pd.DataFrame(rows[:-1]).to_csv(f,index=False)
            with self.assertRaises(ValueError):
                g.analyze(p)

    def test_secondary_grid(self):
        w, meta = g.render(self.x, transmit, g.GRIDS['secondary'])
        self.assertEqual(w.shape, (34, 32000))
        _, primary = g.render(self.x, transmit)
        self.assertEqual(primary, [m for m in meta if m['level'] != -20])
        self.assertEqual(max(g.LEVELS), -24)

    def test_audit_and_paired_comparison(self):
        panels = {'MiniIMin': {1: 2, 0: 1}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for profile, levels in g.GRIDS.items():
                folder = root/profile
                folder.mkdir()
                _, meta = g.render(self.x, transmit, levels)
                rows = []
                for clip, real in [('A', 1), ('B', 0), ('C', 1)]:
                    skip = clip == 'C' and profile == 'secondary'
                    for view in ([{}] if skip else meta):
                        rows.append(dict(**view, corpus='MiniIMin', clip=clip, real=real,
                                         prompt='001', group='x', model='audit',
                                         excluded='headroom' if skip else ''))
                table = pd.DataFrame(rows)
                table.to_csv(folder/'MiniIMin_audit.csv', index=False)
                table['model'] = 'aasist'
                table['threshold'] = 0
                table['score'] = np.where((table.real == 1) & (table.level != -20), 1, -1)
                table.to_csv(folder/'MiniIMin_aasist.csv', index=False)
            g.compare(root, panels, ('aasist',))
            common = root/'common'
            self.assertEqual(set(pd.read_csv(common/'members.csv')['clip']), {'A','B'})
            pairs = pd.read_csv(common/'paired_endpoints.csv')
            self.assertTrue((pairs.n == 1).all())
            self.assertTrue((pairs.new_errors == pairs.real).all())
            self.assertTrue((pairs.additional_flips == pairs.real).all())
            self.assertTrue((pairs.mean_score_delta == -2*pairs.real).all())
            for profile in g.GRIDS:
                self.assertTrue((pd.read_csv(common/profile/'rank.csv').pairs == 1).all())
            self.assertTrue((pd.read_csv(root/'primary'/'rank.csv').pairs == 2).all())
            f = root/'secondary'/'MiniIMin_audit.csv'
            corrupted = pd.read_csv(f, dtype={'prompt': str})
            corrupted.loc[0,'digest'] = '0'*64
            corrupted.to_csv(f,index=False)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                g.audit_summary(root, panels)
