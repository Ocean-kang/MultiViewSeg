import json
import sys
from pathlib import Path

index, explicit, split = sys.argv[1:]
raw = json.loads(Path(index).read_text())
rows = raw['images'] if isinstance(raw, dict) else raw
names = [Path(rows[i]['file_name']) for i in (0, len(rows)//2, -1)]
roots = [Path(explicit)] if explicit else [
    Path(base)/suffix for base in ['data/coco2014','data/coco','data/mscoco2014',
                                   '../Talking2dino/Talk2DINO/data/coco2014',
                                   '../Talk2DINO/data/coco2014','data','.']
    for suffix in [split+'2014','images/'+split+'2014','images','']]
for root in roots:
    if all((root / n).is_file() for n in names):
        print(root.resolve())
        break
else:
    sys.exit(f'Set {split.upper()}_IMAGES to the directory containing {names[0]}')
