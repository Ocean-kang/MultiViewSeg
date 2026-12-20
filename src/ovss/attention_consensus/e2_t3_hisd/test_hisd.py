"""CPU integration with real upstream manifest, fitting_data and dense scoring."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from .select_heads import *
from .dense_mapping import DenseScorer
from consensusalign.data import fitting_data

torch.manual_seed(7)
torch.set_num_threads(2)
with TemporaryDirectory() as tmp:
    root=Path(tmp)
    for split,n in [('train',17),('val',8)]:
        base=root/split
        ids=list(map(str,range(n)))
        write_json(base/'index.json',[dict(image_id=i,file_name=i+'.jpg') for i in ids])
        m=dict(layout='paired-corpus',row_index='index.json',vision={},text={})
        for name in NAMES+['mpnet','clip_vitl14','distilroberta']:
            vision=name in NAMES
            file=base/(name+'.pt')
            torch.save(torch.randn((n,768) if vision else (n,5,768)),file)
            write_json(str(file)+'.meta.json',dict(image_ids=ids))
            m['vision' if vision else 'text'][name]=dict(path=file.name)
        write_json(base/'e2_t3.json',m)
    for scope in ('global','instance'):
        dest=root/scope
        main(root,dest,0,5,scope,['min','random','max','all'])
        assert len((dest/'subsets.csv').read_text().splitlines())==793
        means=[]
        for mode in ('min','random','max','all'):
            folder=dest/mode
            for split in ('train','val'):
                path=folder/split/'e2_t3.json'
                m=read_manifest(path)
                validate_manifest_identity(path,m)
            m=read_manifest(folder/'train/e2_t3.json')
            data,rows,anchors=fitting_data(m,seed_at(0),0)
            assert anchors is None and not set(rows['vision'].tolist()) & set(rows['text'].tolist())
            assert all(torch.allclose(t.norm(dim=1),torch.ones(8)) for t in data['vision'].values())
            import json
            means.append(json.loads((folder/'selection.json').read_text())['mean'])
            model=SimpleNamespace(state={key:dict(order=list(data[key])) for key in data},
                interface=lambda h,t: SimpleNamespace(mean_x=torch.zeros(768),mean_y=torch.zeros(768),weight=torch.eye(768)))
            scorer=DenseScorer(model,data['text'],'cpu')
            assert len(scorer.maps)==(36 if mode=='all' else 15)
            assert scorer.score(torch.randn(1,4,768)).shape==(1,4,9)
        assert means[0]<=means[1]<=means[2]
print('HISD CPU test passed')
