"""Instructor's Week 4 thresholds, with explicit incomplete-evidence states."""
import argparse
import json
from pathlib import Path


def summarize(configurations, annotation=None):
    expected={.6,.8,1.0};seen=set();records=[];hashes=set();reference=None
    for headroom, diversity in configurations:
        config=headroom['candidate_configuration']
        if (config['model']!='nvidia/Alpamayo-1.5-10B' or headroom['candidate_k']!=16
                or headroom['clips']!=300 or diversity['clips']!=300 or diversity['k']!=16
                or config!=diversity['configuration']):
            raise ValueError('Checks require matching Alpamayo 1.5 K16 full-dev configurations')
        temperature=config['temperature']
        if temperature not in expected or temperature in seen:raise ValueError('Wrong or duplicate temperature')
        seen.add(temperature)
        stable={key:value for key,value in config.items() if key!='temperature'}
        if reference is None:reference=stable
        elif stable!=reference:raise ValueError('Sweep settings or revisions differ across temperatures')
        if not diversity.get('parser_source_sha256'):raise ValueError('Intent diversity needs a frozen parser hash')
        hashes.add(diversity['parser_source_sha256'])
        curve=next(r for r in headroom['curves'] if r['k']==16)['strata']['all']
        records.append((temperature,headroom,diversity,curve))
    if len(hashes)>1:raise ValueError('Diversity configurations use different parsers')
    if seen!=expected:return dict(status='INCOMPLETE_SWEEP',completed_temperatures=sorted(seen))
    winner=min(records,key=lambda r:(r[3]['methods']['oracle_best_of_k']['ade_6.4s'],r[0]))
    temperature,headroom,diversity,curve=winner
    relative=curve['oracle_relative_improvement_over_default_95ci']
    fraction=diversity['fraction_clips_with_two_or_more_parsed_intents']
    a=relative['relative_improvement'] is not None and relative['relative_improvement']>=.20
    b=fraction>=.15
    c=None;accuracy=None
    if annotation is not None:
        if annotation['rows']!=150 or annotation['parser_sha256'] not in hashes:
            raise ValueError('Held-out score does not match the 150-text frozen parser evaluation')
        accuracy={field:annotation['parser_accuracy'][field]['accuracy'] for field in ('long','lat')}
        if any(not 0<=v<=1 for v in accuracy.values()):raise ValueError('Invalid accuracy')
        c=all(v>=.85 for v in accuracy.values())
    status=('AWAITING_HUMAN_VALIDATION' if c is None else
            'REVIEW_RESEARCH_DIRECTION' if not a or not b else
            'PARSER_ACCURACY_BELOW_THRESHOLD' if not c else 'GO_CRITERIA_MET')
    return dict(status=status,best_temperature=temperature,check_a=dict(passed=a,minimum=.20,**relative),
                check_b=dict(passed=b,minimum=.15,fraction=fraction),
                check_c=dict(passed=c,minimum_per_field=.85,accuracy=accuracy),
                note='Best temperature minimizes oracle ADE@6.4s over the three requested temperatures. These checks do not establish driving safety.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--headroom',type=Path,nargs='+',required=True)
    p.add_argument('--diversity',type=Path,nargs='+',required=True)
    p.add_argument('--annotation-score',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if len(a.headroom)!=len(a.diversity):p.error('Pair one diversity file with each headroom file')
    read=lambda path:json.loads(path.read_text())
    result=summarize([(read(h),read(d)) for h,d in zip(a.headroom,a.diversity)],
                     read(a.annotation_score) if a.annotation_score else None)
    with a.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)


if __name__=='__main__':main()
