import tempfile
import unittest
from pathlib import Path
from PIL import Image
from ovss.attention_consensus.e2_t3_cross_dataset.protocol import (
    rgb_hash, caption_key, sample_clean, arm_rows, shuffled, digest, BENCHMARKS, benchmark_config)


def row(i, fp=None, caption=None):
    return {'image_id':str(i),'file_name':f'{i}.jpg','fp':fp or f'h{i}',
            'captions':[caption or f'caption {i}']*5}


class ProtocolTests(unittest.TestCase):
    def test_exact_rgb_across_encodings(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,c=(Path(d)/f for f in ('a.png','b.bmp','c.png'))
            im=Image.new('RGB',(5,7),(12,100,200)); im.save(a); im.save(b)
            Image.new('RGB',(5,7),(12,100,201)).save(c)
            self.assertEqual(rgb_hash(a),rgb_hash(b)); self.assertNotEqual(rgb_hash(a),rgb_hash(c))

    def test_clean_sample_and_reproducibility(self):
        candidates=[row(0,'eval'),row(1,'duplicate'),row(2,'duplicate'),row(3,caption='held out'),row(4),row(5),row(6)]
        args=(candidates,4,123,'test',lambda r:r['fp'],{'eval'})
        x,report=sample_clean(*args,group_key=caption_key,forbidden_groups={caption_key(row(9,caption='held out'))})
        y,_=sample_clean(*args,group_key=caption_key,forbidden_groups={caption_key(row(9,caption='held out'))})
        self.assertEqual(x,y); self.assertEqual(len({r['rgb_sha256'] for r in x}),4)
        self.assertNotIn('0',{r['image_id'] for r in x}); self.assertNotIn('3',{r['image_id'] for r in x})
        self.assertEqual(report['selected'],4)

    def test_disjoint_full_cross(self):
        a=[row(i) for i in range(100)]; b=[row(i) for i in range(100,200)]; ade=[row(f'ADE_{i}') for i in range(100)]
        s=arm_rows(a,b,ade,123); ids=lambda r:{x['image_id'] for x in r}
        self.assertFalse(ids(s['coco_a']) & ids(s['text_b']))
        self.assertEqual(ids(s['coco_b']),ids(s['text_b']))
        self.assertNotEqual(s['coco_b'],s['text_b'])
        self.assertFalse(ids(s['ade']) & ids(s['text_b']))
        self.assertEqual(s,arm_rows(a,b,ade,123))

    def test_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'eligible rows'):
            sample_clean([row(1,'eval')],1,0,'x',lambda r:r['fp'],{'eval'})

    def test_caption_key_and_benchmarks(self):
        self.assertEqual(caption_key(row(1,caption='  Cat  HERE ')),caption_key(row(2,caption='cat here')))
        self.assertEqual(len(BENCHMARKS),7)
        self.assertEqual(benchmark_config('ade150').name,'ade150.local.json')
        self.assertEqual(benchmark_config('voc21').name,'voc21.json')
        self.assertEqual(digest({'a':1,'b':2}),digest({'b':2,'a':1}))


class UpstreamContractTests(unittest.TestCase):
    def test_native_unpaired_never_halves(self):
        try:
            from consensusalign.data import read_manifest, fitting_data, seed_at, load_features
        except ModuleNotFoundError as exc:
            self.skipTest(f'Full upstream checkout required: {exc}')
        import torch, json
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); v=torch.randn(8,6); t=torch.randn(8,5,6)
            torch.save(v,d/'v.pt'); torch.save(t,d/'t.pt')
            p=d/'m.json'; p.write_text(json.dumps({'layout':'unpaired','vision':{'v':{'path':'v.pt'}},'text':{'t':{'path':'t.pt'}}}))
            m=read_manifest(p); data,rows,anchors=fitting_data(m,seed_at(0),num_pairs=0)
            self.assertIsNone(anchors); self.assertEqual(rows,{'vision':None,'text':None})
            self.assertEqual(data['vision']['v'].shape,(8,6)); self.assertEqual(data['text']['t'].shape,(8,6))
            self.assertTrue(torch.equal(data['text']['t'],load_features(m['text']['t'])))
            with self.assertRaises(ValueError): fitting_data(m,seed_at(0),num_pairs=1)

if __name__=='__main__': unittest.main()
