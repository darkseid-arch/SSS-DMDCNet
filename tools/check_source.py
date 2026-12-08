"""Standard-library static checks. Does not import project modules or torch."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import struct
from urllib.parse import unquote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='SOURCE_CHECKS.json')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sources = sorted(root.rglob('*.py'))
    parsed = {p:ast.parse(p.read_text(encoding='utf-8'),filename=str(p)) for p in sources}
    for path, tree in parsed.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                directory = path.parent
                for _ in range(node.level-1):
                    directory=directory.parent
                target=directory.joinpath(*(node.module or '').split('.'))
            elif node.module and (node.module.startswith('sonar_dmdc') or node.module in ('gpu_runtime',)):
                target=root.joinpath(*node.module.split('.'))
            else:
                continue
            assert target.with_suffix('.py').is_file() or (target/'__init__.py').is_file(), (path,node.lineno,target)
    model_tree=parsed[root/'sonar_dmdc/model.py']
    fields={node.target.id for parent in model_tree.body if isinstance(parent,ast.ClassDef) and parent.name=='ModelConfig'
            for node in parent.body if isinstance(node,ast.AnnAssign)}
    configs=['gpu_config.json','configs/sonar_semantic.json','configs/sonar_binary.json']
    for name in configs:
        cfg=json.loads((root/name).read_text(encoding='utf-8'))
        m,d,t,v=(cfg[key] for key in ('model','data','training','validation'))
        assert not set(m)-fields, (name,set(m)-fields)
        assert m['num_classes']==d['num_classes']==len(d['class_names'])==len(d['palette'])
        assert m['in_channels']==len(d['channels']) and len(m['widths'])==5 and min(m['widths'])>=8
        assert m['tree_channels']%m['tree_groups']==0 and m['edge_kernel']%2==1
        assert t['epochs']>t['tree_warmup_epochs']>=0 and min(t['batch_size'],t['epochs'])>0
        assert 0<t['min_lr']<=t['lr'] and t['hold_epochs']>=0
        assert 0<=t['alpha']<=1 and t['boundary_gamma']>=0
        assert t['boundary_window']%2==t['ssim_window']%2==1
        assert d['crop_size']>=32 and 0<=v['overlap']<v['size']
        assert d['ignore_index']>=m['num_classes']
        if d['label_mode']=='binary':
            fg,bg,ignore=map(set,(d['foreground_values'],d['background_values'],d['ignore_values']))
            assert m['num_classes']==2 and fg and bg and not(fg&bg or fg&ignore or bg&ignore)
        for key in ('train','val','test'):
            assert isinstance(d[key],str) and d[key].endswith('.json')
    profile=json.loads((root/'gpu_profile.json').read_text(encoding='utf-8'))
    for command,parts in profile['commands'].items():
        assert (root/parts[0]).is_file() and command in ('train','validate','predict')
    link_count=0
    for path in root.rglob('*.md'):
        content=path.read_text(encoding='utf-8')
        for match in re.finditer(r'\[[^\]]*\]\(([^)]+)\)',content):
            href=match[1].strip('<>')
            if '://' in href or href.startswith('#'):
                continue
            target=path.parent/unquote(href.split('#')[0])
            assert target.exists(), (path,href)
            link_count+=1
    html=(root/'demo.html').read_text(encoding='utf-8')
    match=re.search(r'<script id="demo-data" type="application/json">(.*?)</script>',html,re.S)
    assert match
    payload=json.loads(match[1])
    external=json.loads((root/'assets/demo_payload.json').read_text(encoding='utf-8'))
    assert payload==external and len(payload['samples'])==5
    provenance=json.loads((root/'assets/real_imagery/provenance.json').read_text(encoding='utf-8'))
    assert provenance['figure']==9 and provenance['page']==9
    assert [s['id'] for s in payload['samples']]==['aircraft','ship','car','human_body','mine']
    for sample,record in zip(payload['samples'],provenance['samples']):
        raw=base64.b64decode(sample['image'].split(',',1)[1],validate=True)
        assert raw==(root/sample['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sample['sha256']==record['sha256']
        assert raw[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',raw[16:24])==(208,208)
        assert sample['prediction'] is None
    assert 'fetch(' not in html and '<script src=' not in html
    assert 'No model prediction loaded' in html and 'No pretrained weights bundled' in html
    text_files=[]
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.md','.json','.html','.cff','.txt'):
            content=path.read_text(encoding='utf-8')
            assert not re.search('[\u4e00-\u9fff\ufffd]',content), ('Non-English/replacement text',path)
            text_files.append(path)
    result={'status':'passed','mode':'static_only','python_sources':len(sources),'training_profiles':len(configs),
            'local_markdown_links':link_count,'real_image_samples':5,'default_predictions':0,
            'checks':['Python AST','local imports','configuration invariants','GPU entry points',
                      'local Markdown links','embedded PNG bytes/dimensions/SHA256','English text'],
            'model_imported':False,'model_executed':False,'gpu_probed':False,
            'numerical_runtime_checks':'supplied_not_executed',
            'limits':'Static checks do not establish numerical correctness, memory capacity or benchmark accuracy.'}
    output=Path(args.output)
    if not output.is_absolute():
        output=root/output
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
