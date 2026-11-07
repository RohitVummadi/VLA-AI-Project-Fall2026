"""Capture a failed dev clip's generated tokens at two uniform length limits.

Diagnostic only, not a substitute for any full-dev configuration. No upstream
source, sampling seed, image input or model weight is modified.
"""
import argparse
import json
from pathlib import Path
from sampling.sample import Runner, parser as sample_parser
from sampling.common import clip_seed, encode_row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--model-revision',required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    clip='a5c6020d-f712-42d2-a924-3f5175baf852'
    config=sample_parser().parse_args(['--model','1.5','--clip-ids',clip,'--k','1',
        '--temperature','.6','--seed','42','--model-revision',args.model_revision,
        '--decoded-cache-dir','/scratch/rvummad/week4-decoded-cache','--output',str(args.output_dir/'unused.jsonl')])
    runner=Runner(config)
    original=runner.model.vlm.generate
    captured={}
    def generate(*positional,**keywords):
        output=original(*positional,**keywords)
        inputs=keywords.get('input_ids')
        assert inputs is not None,'Cannot identify generated token boundary'
        tokens=output.sequences[:,inputs.shape[-1]:]
        captured.update(generated_token_count=int(tokens.shape[-1]),
                        generated_text=runner.model.tokenizer.batch_decode(tokens,skip_special_tokens=False))
        return output
    runner.model.vlm.generate=generate
    results=[]
    for limit in (256,512):
        captured.clear();config.max_generation_length=limit
        rows,metrics=runner.run_clip(clip,clip_seed(42,clip),warmup=0)
        entry=dict(clip_id=clip,k=1,temperature=.6,max_generation_length=limit,
                   seed=clip_seed(42,clip),metrics=metrics,**captured)
        try:
            encoded=''.join(encode_row(row) for row in rows)
            (args.output_dir/f'length{limit}.jsonl').write_text(encoded)
            entry['valid_pair']=True
        except Exception as error:
            entry.update(valid_pair=False,error_type=type(error).__name__)
        entry['trajectory_marker_present']=all('<|traj_future_start|>' in text for text in captured['generated_text'])
        results.append(entry)
        (args.output_dir/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{key:r[key] for key in ('max_generation_length','generated_token_count',
                    'valid_pair','trajectory_marker_present')} for r in results],indent=2))


if __name__=='__main__':main()
