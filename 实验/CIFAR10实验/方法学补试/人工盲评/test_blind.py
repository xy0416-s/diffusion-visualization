"""Synthetic unit fixtures only. No artificial response files are emitted."""
import io
import unittest
import zipfile

import numpy as np
from PIL import Image
from blind import HERE, PRIVATE, build, csv_bytes
from score_ratings import FIELDS, agreement, parse_sheet, summarize


class BlindTest(unittest.TestCase):
    def test_public_container(self):
        for wave in 'AB':
            with zipfile.ZipFile(HERE / f'评阅{wave}.zip') as z:
                self.assertEqual(len(z.namelist()), 98)
                expected = {f'{wave}{i:03}' for i in range(1, 97)}
                self.assertEqual(set(z.namelist()), {'填写说明.txt','评分.csv'}|{f'图片/{x}.png' for x in expected})
                sheet, person = parse_sheet(z.read('评分.csv'), expected)
                self.assertFalse(any(sheet.values()))
                self.assertIsNone(person)
                images = [s for s in z.infolist() if s.filename.endswith('.png')]
                self.assertEqual(len({s.compress_size for s in images}), 1)
                self.assertTrue(all(s.compress_type == zipfile.ZIP_STORED for s in images))
                with Image.open(io.BytesIO(z.read(images[0].filename))) as im:
                    self.assertEqual(im.size,(128,128))
                    self.assertEqual(im.info,{})

    @unittest.skipUnless((PRIVATE / "protocol.json").is_file(), "重建原评阅包需要汇总者的抽样方案")
    def test_rebuild_private_packet(self):
        generated = build()
        self.assertIn(PRIVATE / 'key.csv', generated)
        for path, data in generated.items():
            self.assertTrue(path.read_bytes() == data, f"Rebuilt packet differs in {path.name}")

    def test_score_matching_unclear_and_empty(self):
        # Each stratum has two roots with four paired endpoints.
        keys = [dict(stratum=h, root=r, direction=d, sign=s, A='a'+str(i), B='b'+str(i))
                for i, (h,r,d,s) in enumerate((h,r,d,s) for h in range(2) for r in range(2)
                                              for d in range(2) for s in (-1,1))]
        protocol = dict(boot_seed=5, boot_reps=50)
        sheets = {w:{k[w]:'' for k in keys} for w in 'AB'}
        self.assertIsNone(summarize(keys, sheets, [None,None], protocol)['primary_estimate'])
        for k in keys:
            for w in 'AB':
                sheets[w][k[w]] = '其他' if k['direction'] else ('船' if k['sign']==1 else '飞机')
        with self.assertRaises(ValueError):
            summarize(keys,sheets,['one','one'],protocol)
        full = summarize(keys,sheets,['one','two'],protocol)
        self.assertEqual(full['primary_ci95'],[2,2])
        self.assertEqual(full['all_root_missingness_bounds'],[2,2])
        sheets['A'][keys[0]['A']] = '无法判断'
        part = summarize(keys,sheets,['one','two'],protocol)
        self.assertEqual(part['complete_roots_by_stratum'],[1,2])
        self.assertIsNone(part['primary_ci95'])
        self.assertLess(part['all_root_missingness_bounds'][0], 2)
        self.assertEqual(part['observed_agreement']['n'],16)

    def test_invalid_input(self):
        def csv(rows):
            return csv_bytes([dict(zip(FIELDS,r)) for r in rows],FIELDS)
        for cases in [[['1','r','飞机'],['1','r','船']], [['x','r','飞机']], [],
                      [['1','','船']], [['1','r','car']]]:
            with self.assertRaises(ValueError):
                parse_sheet(csv(cases), {'1'})
        self.assertIsNone(agreement([('船','船')])['kappa'])


if __name__ == '__main__':
    unittest.main()
